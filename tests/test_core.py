"""Comprehensive automated test suite for earnings-tone-sec-drift-alpha.

Covers:
1. NYSE calendar holidays, early-close half-days, MOC cutoffs, and session alignment.
2. Bitemporal PiT ledger visibility, 10-Q/A amendment resolution, and CIK->ticker history.
3. Clause-bounded negation scope, phrase matching, and causal expanding TF-IDF.
4. Bitwise zero-lookahead invariance under adversarial future-data perturbation.
5. Market Model OLS orthogonality, CAR/BHAR/SCAR/BMP, and White HC1 invariants.
6. End-to-end benchmark signal quality and FastAPI endpoint integration.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from datetime import date, datetime, time, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api import create_app
from src.pead_event_study import (
    MarketModelEstimator,
    PEADEventStudyEngine,
    ReturnPanel,
    fit_hc1_regression,
    summarize_event_group,
)
from src.pit_ledger import (
    NY_TZ,
    FilingRecord,
    NYSECalendar,
    PointInTimeLedger,
    TickerMapping,
)
from src.tone_lexicon import CausalToneEngine, score_section_text

DATA_FILINGS = REPO_ROOT / "data" / "edgar_pit_filings.json"
DATA_RETURNS = REPO_ROOT / "data" / "market_returns.csv"


class TestNYSECalendarAndPiTAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = NYSECalendar()

    def test_holidays_and_early_closes(self) -> None:
        # 2023 Thanksgiving (Thu Nov 23) & Black Friday early close (Fri Nov 24)
        self.assertFalse(self.cal.is_trading_day(date(2023, 11, 23)))
        self.assertTrue(self.cal.is_trading_day(date(2023, 11, 24)))
        self.assertTrue(self.cal.is_early_close(date(2023, 11, 24)))
        self.assertEqual(self.cal.market_close_time(date(2023, 11, 24)), time(13, 0))

        # Good Friday 2024-03-29 & Juneteenth 2024-06-19
        self.assertFalse(self.cal.is_trading_day(date(2024, 3, 29)))
        self.assertFalse(self.cal.is_trading_day(date(2024, 6, 19)))
        # Early close July 3, 2024
        self.assertTrue(self.cal.is_early_close(date(2024, 7, 3)))
        self.assertFalse(self.cal.is_trading_day(date(2024, 7, 4)))

    def test_acceptance_to_actionable_session_regimes(self) -> None:
        # 1. Pre-market with sufficient buffer -> same day OPEN
        s1 = self.cal.align_acceptance_to_actionable_session(
            datetime(2024, 5, 2, 7, 30, 0, tzinfo=NY_TZ), execution_lag_minutes=15
        )
        self.assertEqual(s1.session_regime, "pre_market")
        self.assertEqual(s1.event_day_t0, date(2024, 5, 2))
        self.assertEqual(s1.entry_phase, "OPEN")

        # 2. Pre-market spilling past 09:30 due to 15m lag -> same day CLOSE
        s2 = self.cal.align_acceptance_to_actionable_session(
            datetime(2024, 5, 2, 9, 20, 0, tzinfo=NY_TZ), execution_lag_minutes=15
        )
        self.assertEqual(s2.session_regime, "pre_market")
        self.assertEqual(s2.event_day_t0, date(2024, 5, 2))
        self.assertEqual(s2.entry_phase, "CLOSE")

        # 3. Intraday before MOC cutoff -> same day CLOSE
        s3 = self.cal.align_acceptance_to_actionable_session(
            datetime(2024, 5, 2, 11, 15, 0, tzinfo=NY_TZ), execution_lag_minutes=15
        )
        self.assertEqual(s3.session_regime, "intraday")
        self.assertEqual(s3.event_day_t0, date(2024, 5, 2))
        self.assertEqual(s3.entry_phase, "CLOSE")

        # 4. Early-close day at 12:50 ET + 15m lag exceeds 12:55 MOC cutoff -> skips July 4 to July 5 OPEN
        s4 = self.cal.align_acceptance_to_actionable_session(
            datetime(2024, 7, 3, 12, 50, 0, tzinfo=NY_TZ), execution_lag_minutes=15
        )
        self.assertEqual(s4.event_day_t0, date(2024, 7, 5))
        self.assertEqual(s4.entry_phase, "OPEN")

        # 5. Pre-Thanksgiving after-hours (2023-11-22 16:22 ET) -> 2023-11-24 OPEN, drift T0+2 = 2023-11-28
        s5 = self.cal.align_acceptance_to_actionable_session(
            datetime(2023, 11, 22, 16, 22, 15, tzinfo=NY_TZ), execution_lag_minutes=15, drift_lag_days=2
        )
        self.assertEqual(s5.session_regime, "after_hours")
        self.assertEqual(s5.event_day_t0, date(2023, 11, 24))
        self.assertEqual(s5.drift_entry_date, date(2023, 11, 28))


class TestBitemporalLedgerAndAmendments(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = PointInTimeLedger.from_json(DATA_FILINGS)

    def test_cik_ticker_rename_zero_survivorship(self) -> None:
        # Block Inc. (0001512673) traded as SQ prior to 2024-06-03 and XYZ after
        before_dt = datetime(2024, 5, 15, 12, 0, tzinfo=NY_TZ)
        after_dt = datetime(2024, 7, 15, 12, 0, tzinfo=NY_TZ)
        self.assertEqual(self.ledger.resolve_ticker_at("0001512673", before_dt), "SQ")
        self.assertEqual(self.ledger.resolve_ticker_at("0001512673", after_dt), "XYZ")

    def test_amendment_bitemporal_visibility(self) -> None:
        # Find CAT 2023Q3 original and 10-Q/A amendment
        cat_q3 = [
            f for f in self.ledger.all_filings
            if f.cik == "0000018230" and f.fiscal_period == "2023Q3"
        ]
        self.assertEqual(len(cat_q3), 2)
        orig, amend = sorted(cat_q3, key=lambda x: x.acceptance_datetime)
        self.assertFalse(orig.is_amendment)
        self.assertTrue(amend.is_amendment)
        self.assertEqual(amend.amends_accession, orig.accession_no)

        # Query 1 second BEFORE amendment acceptance -> only original visible
        t_before = datetime.fromtimestamp(amend.acceptance_datetime.timestamp() - 1.0, tz=timezone.utc)
        snap_before = self.ledger.snapshot_as_of(t_before, resolve_amendments=True, cik="0000018230")
        accs_before = {f.accession_no for f in snap_before}
        self.assertIn(orig.accession_no, accs_before)
        self.assertNotIn(amend.accession_no, accs_before)

        # Query AT amendment acceptance -> amendment supersedes original
        snap_after = self.ledger.snapshot_as_of(amend.acceptance_datetime, resolve_amendments=True, cik="0000018230")
        accs_after = {f.accession_no for f in snap_after}
        self.assertNotIn(orig.accession_no, accs_after)
        self.assertIn(amend.accession_no, accs_after)

    def test_corrupted_lookahead_filing_rejected(self) -> None:
        bad = FilingRecord(
            accession_no="9999999999-24-000001",
            cik="9999999999",
            ticker_at_filing="BAD",
            sector="Test",
            form_type="10-Q",
            fiscal_period="2024Q4",
            period_end_date=date(2024, 12, 31),
            acceptance_datetime=datetime(2024, 11, 1, 16, 0, tzinfo=NY_TZ),
            sections={"item_7_mda": "test"},
        )
        with self.assertRaises(ValueError):
            PointInTimeLedger([bad])


class TestNegationScopeAndLexicon(unittest.TestCase):
    def test_negation_scope_and_clause_isolation(self) -> None:
        healthy = score_section_text(
            "item_7_mda",
            "Management identified no material weakness in internal controls and remains without default or covenant breach.",
        )
        self.assertGreaterEqual(healthy.mitigated_neg_hits, 2)
        self.assertEqual(healthy.eff_neg, 0.0)
        self.assertGreater(healthy.net_tone, 0.0)

        negated_pos = score_section_text(
            "item_7_mda",
            "We were unable to sustain growth and did not achieve margin expansion.",
        )
        self.assertGreaterEqual(negated_pos.negated_pos_hits, 2)
        self.assertLess(negated_pos.net_tone, 0.0)

        # Negation before ', however' must NOT cancel 'declined' after clause break
        clause_split = score_section_text(
            "item_7_mda",
            "We saw no impairment, however revenue declined sharply.",
        )
        self.assertEqual(clause_split.mitigated_neg_hits, 1)
        self.assertGreater(clause_split.eff_neg, 0.5)
        self.assertIn("declined", clause_split.matched_neg_terms)

        # Negation on negative term before 'and' must NOT flip subsequent positive words
        non_bleed = score_section_text(
            "item_7_mda",
            "Management found no material weakness and achieved strong revenue growth.",
        )
        self.assertEqual(non_bleed.mitigated_neg_hits, 1)
        self.assertEqual(non_bleed.negated_pos_hits, 0)
        self.assertIn("strong", non_bleed.matched_pos_terms)
        self.assertIn("growth", non_bleed.matched_pos_terms)

    def test_prior_filing_isolation_no_amendment_leak(self) -> None:
        ledger = PointInTimeLedger.from_json(DATA_FILINGS)
        # CAT 2023Q4 was filed in Feb 2024 after CAT 2023Q3 10-Q/A (Nov 2023), so its prior is 10-Q/A;
        # whereas if we query CAT 2023Q4 with an artificial cutoff before 10-Q/A, prior falls back to original 10-Q.
        cat_filings = [f for f in ledger.all_filings if f.cik == "0000018230"]
        cat_q3_orig = next(f for f in cat_filings if f.fiscal_period == "2023Q3" and not f.is_amendment)
        cat_q3_amend = next(f for f in cat_filings if f.fiscal_period == "2023Q3" and f.is_amendment)
        cat_q4 = next(f for f in cat_filings if f.fiscal_period == "2023Q4")

        prior_at_q4 = ledger.prior_filing_for(cat_q4)
        self.assertIsNotNone(prior_at_q4)
        self.assertEqual(prior_at_q4.accession_no, cat_q3_amend.accession_no)

        # If cutoff is set right before the amendment, future amendment cannot leak as prior
        t_pre_amend = datetime.fromtimestamp(cat_q3_amend.acceptance_datetime.timestamp() - 10.0, tz=timezone.utc)
        prior_before_amend = ledger.prior_filing_for(cat_q4, as_of_dt=t_pre_amend)
        self.assertIsNotNone(prior_before_amend)
        self.assertEqual(prior_before_amend.accession_no, cat_q3_orig.accession_no)


class TestStrictZeroLookaheadInvariance(unittest.TestCase):
    def test_bitwise_causal_invariance_under_future_perturbation(self) -> None:
        """Perturbing filings & returns strictly after T_cut must leave <= T_cut bitwise identical."""
        ledger_orig = PointInTimeLedger.from_json(DATA_FILINGS)
        panel_orig = ReturnPanel.from_csv(DATA_RETURNS)
        cutoff_dt = datetime(2024, 3, 1, 0, 0, tzinfo=NY_TZ)
        cutoff_date = date(2024, 3, 1)

        engine_orig = PEADEventStudyEngine(ledger=ledger_orig, panel=panel_orig, tone_engine=CausalToneEngine())
        feats_orig = engine_orig.tone_engine.score_corpus_causally(ledger_orig, include_amendments=False)
        bt_orig = engine_orig.run_calendar_backtest(holding_days=20, tx_cost_bps=5.0)

        # Mutate EVERY filing accepted strictly after cutoff_dt with adversarial text & EPS
        mutated_filings: list[FilingRecord] = []
        for f in ledger_orig.all_filings:
            if f.acceptance_datetime > cutoff_dt:
                mutated_filings.append(
                    FilingRecord(
                        accession_no=f.accession_no,
                        cik=f.cik,
                        ticker_at_filing=f.ticker_at_filing,
                        sector=f.sector,
                        form_type=f.form_type,
                        fiscal_period=f.fiscal_period,
                        period_end_date=f.period_end_date,
                        acceptance_datetime=f.acceptance_datetime,
                        amends_accession=f.amends_accession,
                        eps_actual=-999.0,
                        eps_consensus=100.0,
                        eps_std=0.01,
                        sections={
                            "item_7_mda": "bankruptcy default impairment write-down layoff litigation " * 20,
                            "qa_transcript": "catastrophic failure slowdown contraction " * 15,
                            "item_1a_risk_factors": "insolvency covenant breach fraud subpoena " * 15,
                        },
                    )
                )
            else:
                mutated_filings.append(f)

        # Mutate ALL returns strictly after cutoff_date
        cik_c2c_mut = {k: v.copy() for k, v in panel_orig.cik_c2c.items()}
        cik_o2c_mut = {k: v.copy() for k, v in panel_orig.cik_o2c.items()}
        mkt_mut = panel_orig.mkt_ret.copy()
        for idx, d in enumerate(panel_orig.dates):
            if d > cutoff_date:
                mkt_mut[idx] = -0.25
                for cik in cik_c2c_mut:
                    cik_c2c_mut[cik][idx] = 0.45
                    cik_o2c_mut[cik][idx] = -0.35

        ledger_mut = PointInTimeLedger(mutated_filings, ledger_orig.security_master)
        panel_mut = ReturnPanel(panel_orig.dates, mkt_mut, panel_orig.rf_daily.copy(), cik_c2c_mut, cik_o2c_mut)
        engine_mut = PEADEventStudyEngine(ledger=ledger_mut, panel=panel_mut, tone_engine=CausalToneEngine())

        feats_mut = engine_mut.tone_engine.score_corpus_causally(ledger_mut, include_amendments=False)
        bt_mut = engine_mut.run_calendar_backtest(holding_days=20, tx_cost_bps=5.0)

        # Verify bitwise exact invariance of all NLP features at acceptance_datetime <= cutoff_dt
        pre_orig = [f for f in feats_orig if f.acceptance_datetime <= cutoff_dt]
        pre_mut = [f for f in feats_mut if f.acceptance_datetime <= cutoff_dt]
        self.assertGreater(len(pre_orig), 20)
        self.assertEqual(len(pre_orig), len(pre_mut))

        for a, b in zip(pre_orig, pre_mut):
            self.assertEqual(a.accession_no, b.accession_no)
            self.assertEqual(a.weighted_net_tone, b.weighted_net_tone)
            self.assertEqual(a.tfidf_net_tone, b.tfidf_net_tone)
            self.assertEqual(a.delta_tone, b.delta_tone)
            self.assertEqual(a.risk_factor_change, b.risk_factor_change)
            self.assertEqual(a.raw_composite_tone, b.raw_composite_tone)
            self.assertEqual(a.causal_tone_z, b.causal_tone_z)
            self.assertEqual(a.corpus_docs_prior, b.corpus_docs_prior)

        # Verify exact invariance of daily backtest returns for dates <= cutoff_date
        for d_str, r_o in zip(bt_orig.daily_dates, bt_orig.daily_returns):
            if date.fromisoformat(d_str) <= cutoff_date:
                idx_m = bt_mut.daily_dates.index(d_str)
                self.assertEqual(r_o, bt_mut.daily_returns[idx_m])


class TestMarketModelAndEconometricInvariants(unittest.TestCase):
    def test_exact_linear_ols_and_orthogonality(self) -> None:
        cal = NYSECalendar()
        days = cal.trading_days_between(date(2023, 1, 3), date(2023, 10, 20))
        n = len(days)
        rng = np.random.default_rng(42)
        mkt = rng.normal(0.0005, 0.01, size=n)
        rf = np.full(n, 0.00015)
        true_alpha = 0.0004
        true_beta = 1.25
        c2c = rf + true_alpha + true_beta * (mkt - rf)

        # Inject known abnormal shock at T0 and [2, 5]
        t0_idx = 160
        t0_date = days[t0_idx]
        c2c[t0_idx] += 0.03
        c2c[t0_idx + 2 : t0_idx + 6] += 0.01

        panel = ReturnPanel(
            dates=days,
            mkt_ret=mkt,
            rf_daily=rf,
            cik_c2c={"0000000001": c2c},
            cik_o2c={"0000000001": c2c},
        )
        est = MarketModelEstimator(est_start_offset=-130, est_end_offset=-11)
        fit = est.fit_pre_event(panel, "0000000001", t0_date)

        self.assertAlmostEqual(fit.alpha, true_alpha, places=12)
        self.assertAlmostEqual(fit.beta, true_beta, places=12)
        self.assertEqual(fit.n_est_days, 120)

        car_2_5, bhar_2_5, scar_2_5 = est.compute_window_metrics(panel, fit, 2, 5, entry_phase="CLOSE")
        self.assertAlmostEqual(car_2_5, 0.04, places=10)
        self.assertGreater(bhar_2_5, car_2_5)  # positive compounding exceeds sum
        self.assertGreater(scar_2_5, 0.0)

    def test_patell_bmp_and_hc1_statistics(self) -> None:
        cars = [0.04, 0.03, 0.05, 0.02, 0.06]
        bhars = [0.041, 0.0305, 0.051, 0.0202, 0.062]
        scars = [1.8, 1.4, 2.2, 0.9, 2.5]
        est_days = [120, 120, 120, 120, 120]
        grp = summarize_event_group("Positive", cars, bhars, scars, est_days)
        self.assertEqual(grp.n_events, 5)
        self.assertAlmostEqual(grp.win_rate, 1.0)
        self.assertGreater(grp.t_stat_bmp, 4.0)
        self.assertLess(grp.p_val_bmp, 0.02)

        ledger = PointInTimeLedger.from_json(DATA_FILINGS)
        panel = ReturnPanel.from_csv(DATA_RETURNS)
        study = PEADEventStudyEngine(ledger=ledger, panel=panel).run_event_study()
        reg = fit_hc1_regression(study["events"], target="car_2_20")
        self.assertEqual(reg.n_obs, 64)
        self.assertGreater(reg.r_squared, 0.0)
        self.assertEqual(len(reg.coefficients), len(reg.hc1_std_errors))


class TestEndToEndBenchmarkAndFastAPI(unittest.TestCase):
    def test_benchmark_signal_and_api_endpoints(self) -> None:
        ledger = PointInTimeLedger.from_json(DATA_FILINGS)
        panel = ReturnPanel.from_csv(DATA_RETURNS)
        engine = PEADEventStudyEngine(ledger=ledger, panel=panel, tone_engine=CausalToneEngine())

        study = engine.run_event_study()
        self.assertEqual(len(study["events"]), 64)
        top = study["group_stats"]["top_tone_tertile_car_2_20"]
        bot = study["group_stats"]["bottom_tone_tertile_car_2_20"]
        self.assertGreater(top.mean_car, bot.mean_car)
        self.assertGreater(study["long_short_spread"]["mean_spread_car_2_20"], 0.02)

        bt = engine.run_calendar_backtest(holding_days=20, tx_cost_bps=5.0)
        self.assertGreater(bt.n_trades, 30)
        self.assertGreater(bt.cumulative_return, 0.0)
        self.assertGreater(bt.sharpe_ratio, 0.5)

        # FastAPI integration check
        app = create_app(DATA_FILINGS, DATA_RETURNS)
        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["filings_loaded"], 66)

        r_snap = client.post("/pit/snapshot", json={"as_of_datetime": "2023-08-15T16:00:00-04:00"})
        self.assertEqual(r_snap.status_code, 200)
        snap_data = r_snap.json()
        self.assertGreater(snap_data["visible_count"], 10)
        for item in snap_data["filings"]:
            self.assertLessEqual(
                datetime.fromisoformat(item["acceptance_datetime"]),
                datetime.fromisoformat("2023-08-15T16:00:00-04:00"),
            )

        r_score = client.post(
            "/nlp/score-text",
            json={
                "cik": "0001045810",
                "ticker": "NVDA",
                "fiscal_period": "2024Q4",
                "period_end_date": "2024-12-31",
                "acceptance_datetime": "2025-02-20T16:20:00-05:00",
                "sections": {
                    "item_2_02_release": "Record revenue beat expectations with margin expansion and raised guidance.",
                    "item_7_mda": "Free cash flow accelerated with no material weakness in controls.",
                    "qa_transcript": "We are definitely committed to durable operating leverage and strong backlog.",
                },
            },
        )
        self.assertEqual(r_score.status_code, 200)
        score_json = r_score.json()
        self.assertGreater(score_json["weighted_net_tone"], 0.3)
        self.assertEqual(score_json["actionable_session"]["event_day_t0"], "2025-02-21")

        r_study = client.get("/events/pead-study")
        self.assertEqual(r_study.status_code, 200)
        self.assertEqual(r_study.json()["n_events"], 64)

        r_bt = client.post("/backtest/calendar-portfolio", json={"holding_days": 20, "tx_cost_bps": 5.0})
        self.assertEqual(r_bt.status_code, 200)
        self.assertGreater(r_bt.json()["sharpe_ratio"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
