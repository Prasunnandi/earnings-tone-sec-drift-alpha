"""FastAPI Service and CLI Benchmark Runner for PiT SEC EDGAR Tone & PEAD Alpha."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.pead_event_study import PEADEventStudyEngine, ReturnPanel
from src.pit_ledger import FilingRecord, PointInTimeLedger, parse_iso_datetime
from src.tone_lexicon import CausalToneEngine

DEFAULT_FILINGS_PATH = Path(
    os.environ.get(
        "PIT_FILINGS_PATH",
        Path(__file__).resolve().parent.parent / "data" / "edgar_pit_filings.json",
    )
)
DEFAULT_RETURNS_PATH = Path(
    os.environ.get(
        "PIT_RETURNS_PATH",
        Path(__file__).resolve().parent.parent / "data" / "market_returns.csv",
    )
)


class SnapshotRequest(BaseModel):
    as_of_datetime: str = Field(
        ...,
        description="ISO-8601 timestamp with timezone offset (e.g. 2024-05-15T16:30:00-04:00)",
    )
    resolve_amendments: bool = True
    cik: str | None = None


class ScoreTextRequest(BaseModel):
    cik: str = Field(..., description="10-digit SEC CIK")
    ticker: str = Field(..., description="Point-in-time ticker")
    fiscal_period: str = Field(..., description="Fiscal period identifier e.g. 2024Q4")
    period_end_date: str = Field(..., description="YYYY-MM-DD")
    acceptance_datetime: str = Field(..., description="ISO-8601 acceptance timestamp")
    sections: dict[str, str] = Field(
        ...,
        description="Mapping of SEC sections (item_7_mda, item_1a_risk_factors, item_2_02_release, qa_transcript)",
    )


class BacktestRequest(BaseModel):
    holding_days: int = Field(default=20, ge=1, le=90)
    tx_cost_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    long_quantile: float = Field(default=0.67, gt=0.5, lt=1.0)
    short_quantile: float = Field(default=0.33, gt=0.0, lt=0.5)
    min_warmup_events: int = Field(default=8, ge=3, le=30)
    as_of_datetime: str | None = None


@lru_cache(maxsize=1)
def get_engine(
    filings_path: str = str(DEFAULT_FILINGS_PATH),
    returns_path: str = str(DEFAULT_RETURNS_PATH),
) -> PEADEventStudyEngine:
    ledger = PointInTimeLedger.from_json(filings_path)
    panel = ReturnPanel.from_csv(returns_path)
    lag = int(os.environ.get("PIT_EXECUTION_LAG_MIN", "15"))
    return PEADEventStudyEngine(
        ledger=ledger,
        panel=panel,
        tone_engine=CausalToneEngine(),
        execution_lag_minutes=lag,
    )


def create_app(
    filings_path: Path | None = None,
    returns_path: Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Lookahead-Free Point-in-Time SEC EDGAR & Tone NLP API",
        version="1.0.0",
        description="Bitemporal EDGAR filing ledger, causal Loughran-McDonald tone NLP, and PEAD drift engine.",
    )
    f_path = str(filings_path or DEFAULT_FILINGS_PATH)
    r_path = str(returns_path or DEFAULT_RETURNS_PATH)

    def _eng() -> PEADEventStudyEngine:
        return get_engine(f_path, r_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        eng = _eng()
        return {
            "status": "ok",
            "filings_loaded": len(eng.ledger.all_filings),
            "return_days": len(eng.panel.dates),
            "calendar_start": eng.panel.dates[0].isoformat() if eng.panel.dates else None,
            "calendar_end": eng.panel.dates[-1].isoformat() if eng.panel.dates else None,
            "zero_lookahead_enforced": True,
        }

    @app.post("/pit/snapshot")
    def pit_snapshot(req: SnapshotRequest) -> dict[str, Any]:
        eng = _eng()
        try:
            as_of = parse_iso_datetime(req.as_of_datetime)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        visible = eng.ledger.snapshot_as_of(
            as_of,
            resolve_amendments=req.resolve_amendments,
            cik=req.cik,
        )
        items = []
        for f in visible:
            session = eng.ledger.calendar.align_acceptance_to_actionable_session(
                f.acceptance_datetime,
                execution_lag_minutes=eng.execution_lag_minutes,
            )
            items.append({
                "accession_no": f.accession_no,
                "cik": f.cik,
                "ticker_as_of": eng.ledger.resolve_ticker_at(f.cik, as_of) or f.ticker_at_filing,
                "form_type": f.form_type,
                "fiscal_period": f.fiscal_period,
                "acceptance_datetime": f.acceptance_datetime.isoformat(),
                "session_regime": session.session_regime,
                "event_day_t0": session.event_day_t0.isoformat(),
                "entry_phase": session.entry_phase,
                "drift_entry_date": session.drift_entry_date.isoformat(),
                "sue": f.sue,
            })
        return {
            "as_of_datetime": as_of.isoformat(),
            "visible_count": len(items),
            "filings": items,
        }

    @app.post("/nlp/score-text")
    def score_text(req: ScoreTextRequest) -> dict[str, Any]:
        eng = _eng()
        try:
            acc_dt = parse_iso_datetime(req.acceptance_datetime)
            p_end = date.fromisoformat(req.period_end_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        temp_filing = FilingRecord(
            accession_no="0000000000-00-000000-ADHOC",
            cik=req.cik.zfill(10),
            ticker_at_filing=req.ticker,
            sector="Adhoc",
            form_type="10-Q",
            fiscal_period=req.fiscal_period,
            period_end_date=p_end,
            acceptance_datetime=acc_dt,
            sections=req.sections,
        )
        # Strictly build causal corpus state ONLY up to acc_dt (never future filings)
        prior_visible = eng.ledger.snapshot_as_of(acc_dt, resolve_amendments=False)
        prior_visible = [f for f in prior_visible if f.acceptance_datetime < acc_dt and not f.is_amendment]

        from collections import defaultdict
        doc_freq: dict[str, int] = defaultdict(int)
        raw_hist: list[float] = []
        prior_feats = eng.tone_engine.score_corpus_causally(
            eng.ledger,
            as_of_dt=acc_dt,
            include_amendments=False,
        )
        # Keep only strictly < acc_dt
        strict_prior = [pf for pf in prior_feats if pf.acceptance_datetime < acc_dt]
        prior_by_acc = {pf.accession_no: pf for pf in strict_prior}

        for pf in strict_prior:
            uniq: set[str] = set()
            for sm in pf.section_metrics.values():
                uniq.update(sm.content_counts.keys())
            for term in uniq:
                doc_freq[term] += 1
            raw_hist.append(pf.raw_composite_tone)

        # Find prior filing for same CIK strictly < acc_dt
        same_cik_prior = [
            f for f in prior_visible
            if f.cik == temp_filing.cik and f.fiscal_period < temp_filing.fiscal_period
        ]
        prior_f = same_cik_prior[-1] if same_cik_prior else None
        prior_sec = prior_by_acc[prior_f.accession_no].section_metrics if prior_f and prior_f.accession_no in prior_by_acc else None
        prior_wt = prior_by_acc[prior_f.accession_no].weighted_net_tone if prior_f and prior_f.accession_no in prior_by_acc else None

        feat = eng.tone_engine.score_filing_against_state(
            filing=temp_filing,
            prior_filing=prior_f,
            prior_section_metrics=prior_sec,
            prior_weighted_tone=prior_wt,
            doc_freq_prior=doc_freq,
            n_docs_prior=len(strict_prior),
            raw_history_prior=raw_hist,
            resolved_ticker=req.ticker,
        )
        session = eng.ledger.calendar.align_acceptance_to_actionable_session(
            acc_dt,
            execution_lag_minutes=eng.execution_lag_minutes,
        )
        return {
            "ticker": feat.ticker,
            "cik": feat.cik,
            "acceptance_datetime": feat.acceptance_datetime.isoformat(),
            "actionable_session": {
                "session_regime": session.session_regime,
                "event_day_t0": session.event_day_t0.isoformat(),
                "entry_phase": session.entry_phase,
                "drift_entry_date": session.drift_entry_date.isoformat(),
            },
            "weighted_net_tone": round(feat.weighted_net_tone, 6),
            "tfidf_net_tone": round(feat.tfidf_net_tone, 6),
            "qa_scripted_divergence": round(feat.qa_scripted_divergence, 6),
            "delta_tone": round(feat.delta_tone, 6),
            "risk_factor_change": round(feat.risk_factor_change, 6),
            "uncertainty_ratio": round(feat.uncertainty_ratio, 6),
            "litigious_ratio": round(feat.litigious_ratio, 6),
            "raw_composite_tone": round(feat.raw_composite_tone, 6),
            "causal_tone_z": round(feat.causal_tone_z, 6),
            "corpus_docs_prior": feat.corpus_docs_prior,
        }

    @app.get("/events/pead-study")
    def pead_study(
        as_of_datetime: str | None = Query(default=None),
    ) -> dict[str, Any]:
        eng = _eng()
        as_of = parse_iso_datetime(as_of_datetime) if as_of_datetime else None
        study = eng.run_event_study(as_of_dt=as_of)
        return {
            "n_events": len(study["events"]),
            "group_stats": {k: asdict(v) for k, v in study["group_stats"].items()},
            "long_short_spread": study["long_short_spread"],
            "sue_controlled_regression": asdict(study["sue_controlled_regression"]),
        }

    @app.post("/backtest/calendar-portfolio")
    def calendar_backtest(req: BacktestRequest) -> dict[str, Any]:
        eng = _eng()
        as_of = parse_iso_datetime(req.as_of_datetime) if req.as_of_datetime else None
        res = eng.run_calendar_backtest(
            holding_days=req.holding_days,
            tx_cost_bps=req.tx_cost_bps,
            long_quantile=req.long_quantile,
            short_quantile=req.short_quantile,
            min_warmup_events=req.min_warmup_events,
            as_of_dt=as_of,
        )
        return {
            "holding_days": res.holding_days,
            "tx_cost_bps": res.tx_cost_bps,
            "n_trading_days": res.n_trading_days,
            "n_active_days": res.n_active_days,
            "n_trades": res.n_trades,
            "n_long_trades": res.n_long_trades,
            "n_short_trades": res.n_short_trades,
            "cumulative_return": round(res.cumulative_return, 6),
            "annualized_return": round(res.annualized_return, 6),
            "annualized_volatility": round(res.annualized_volatility, 6),
            "sharpe_ratio": round(res.sharpe_ratio, 4),
            "sortino_ratio": round(res.sortino_ratio, 4),
            "max_drawdown": round(res.max_drawdown, 6),
            "calmar_ratio": round(res.calmar_ratio, 4),
            "trade_win_rate": round(res.trade_win_rate, 4),
            "avg_active_positions": round(res.avg_active_positions, 3),
            "total_cost_drag": round(res.total_cost_drag, 6),
        }

    return app


app = create_app()


def run_cli_benchmark() -> dict[str, Any]:
    """Executes full end-to-end PiT NLP + PEAD study + backtest benchmark."""
    eng = get_engine()
    study = eng.run_event_study()
    bt = eng.run_calendar_backtest(holding_days=20, tx_cost_bps=5.0)
    reg = study["sue_controlled_regression"]
    summary = {
        "filings_loaded": len(eng.ledger.all_filings),
        "events_analyzed": len(study["events"]),
        "group_stats": {k: asdict(v) for k, v in study["group_stats"].items()},
        "long_short_spread": study["long_short_spread"],
        "sue_controlled_regression": asdict(reg),
        "calendar_backtest": {
            "holding_days": bt.holding_days,
            "tx_cost_bps": bt.tx_cost_bps,
            "n_trades": bt.n_trades,
            "n_long_trades": bt.n_long_trades,
            "n_short_trades": bt.n_short_trades,
            "cumulative_return": round(bt.cumulative_return, 6),
            "annualized_return": round(bt.annualized_return, 6),
            "annualized_volatility": round(bt.annualized_volatility, 6),
            "sharpe_ratio": round(bt.sharpe_ratio, 4),
            "sortino_ratio": round(bt.sortino_ratio, 4),
            "max_drawdown": round(bt.max_drawdown, 6),
            "calmar_ratio": round(bt.calmar_ratio, 4),
            "trade_win_rate": round(bt.trade_win_rate, 4),
            "avg_active_positions": round(bt.avg_active_positions, 3),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Lookahead-Free PiT SEC EDGAR Tone & PEAD Engine")
    parser.add_argument("--run-benchmark", action="store_true", help="Run full benchmark and print JSON summary")
    args = parser.parse_args()
    if args.run_benchmark:
        print(json.dumps(run_cli_benchmark(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
