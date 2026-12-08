"""PEAD Event Study, Market-Model CAR/BHAR, Patell/BMP Tests, and Causal Backtester.

Implements lookahead-free econometric validation of Point-in-Time SEC EDGAR
tone signals:
1. Pre-event Market Model OLS estimation strictly over ``[-130, -11]`` trading
   days prior to the actionable event session ``T0``.
2. Abnormal Return (AR), Cumulative Abnormal Return (CAR), Buy-and-Hold
   Abnormal Return (BHAR), and Salinger-adjusted Patell Standardized CAR (SCAR)
   over both announcement ``[0, +1]`` and drift ``[+2, +20]`` / ``[+2, +40]``
   windows.
3. Boehmer-Musumeci-Poulsen (BMP 1991) cross-sectional t-statistics robust to
   event-induced variance clustering.
4. White HC1 heteroskedasticity-robust multivariate regression controlling for
   accounting Standardized Unexpected Earnings (SUE).
5. Zero-lookahead calendar-time long-short portfolio backtester using strictly
   expanding historical quantile cutoffs and transaction cost modeling.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

from src.pit_ledger import ActionableSession, FilingRecord, PointInTimeLedger
from src.tone_lexicon import CausalToneEngine, CausalToneFeatures


@dataclass(frozen=True)
class MarketModelFit:
    """OLS Market Model parameters estimated strictly pre-event."""

    cik: str
    event_day_t0: date
    n_est_days: int
    alpha: float
    beta: float
    residual_std: float
    r_squared: float
    mean_mkt_excess: float
    ss_mkt_excess: float


@dataclass(frozen=True)
class EventAbnormalMetrics:
    """Announcement and post-earnings drift abnormal return metrics for one filing."""

    accession_no: str
    cik: str
    ticker: str
    fiscal_period: str
    acceptance_datetime: datetime
    event_day_t0: date
    drift_entry_date: date
    entry_phase: str
    sue: float
    causal_tone_z: float
    raw_composite_tone: float
    weighted_net_tone: float
    qa_scripted_divergence: float
    delta_tone: float
    risk_factor_change: float
    is_warmed_up: bool
    market_model: MarketModelFit
    car_0_1: float
    scar_0_1: float
    car_2_20: float
    bhar_2_20: float
    scar_2_20: float
    car_2_40: float | None
    bhar_2_40: float | None
    scar_2_40: float | None


@dataclass(frozen=True)
class EventGroupStats:
    """Cross-sectional parametric and standardized abnormal return tests."""

    label: str
    n_events: int
    mean_car: float
    median_car: float
    std_car: float
    mean_bhar: float
    win_rate: float
    mean_scar: float
    t_stat_cs: float
    p_val_cs: float
    z_stat_patell: float
    p_val_patell: float
    t_stat_bmp: float
    p_val_bmp: float


@dataclass(frozen=True)
class RegressionResult:
    """Multivariate OLS regression with White HC1 robust standard errors."""

    target_name: str
    n_obs: int
    r_squared: float
    adj_r_squared: float
    f_stat: float
    f_p_val: float
    feature_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    hc1_std_errors: tuple[float, ...]
    t_stats: tuple[float, ...]
    p_values: tuple[float, ...]


@dataclass(frozen=True)
class BacktestTrade:
    """Individual drift cohort position entered without lookahead."""

    accession_no: str
    cik: str
    ticker: str
    side: int  # +1 Long, -1 Short
    acceptance_datetime: datetime
    entry_date: date
    exit_date: date
    causal_tone_z: float
    raw_composite_tone: float
    sue: float
    gross_return: float
    net_return: float


@dataclass(frozen=True)
class CalendarBacktestResult:
    """Zero-lookahead calendar-time long-short drift portfolio metrics."""

    holding_days: int
    tx_cost_bps: float
    n_trading_days: int
    n_active_days: int
    n_trades: int
    n_long_trades: int
    n_short_trades: int
    cumulative_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    trade_win_rate: float
    avg_active_positions: float
    total_cost_drag: float
    daily_dates: tuple[str, ...]
    daily_returns: tuple[float, ...]
    equity_curve: tuple[float, ...]
    trades: tuple[BacktestTrade, ...]


class ReturnPanel:
    """Indexed daily security and market return panel keyed by immutable CIK."""

    def __init__(
        self,
        dates: Sequence[date],
        mkt_ret: np.ndarray,
        rf_daily: np.ndarray,
        cik_c2c: dict[str, np.ndarray],
        cik_o2c: dict[str, np.ndarray],
    ) -> None:
        self.dates = list(dates)
        self.date_to_idx: dict[date, int] = {d: i for i, d in enumerate(self.dates)}
        self.mkt_ret = mkt_ret
        self.rf_daily = rf_daily
        self.cik_c2c = cik_c2c
        self.cik_o2c = cik_o2c

    @classmethod
    def from_csv(cls, path: str | Path) -> ReturnPanel:
        rows_by_date: dict[date, dict[str, tuple[float, float, float, float]]] = {}
        ciks: set[str] = set()

        with Path(path).open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                d = date.fromisoformat(row["date"])
                cik = str(row["cik"]).zfill(10)
                c2c = float(row["ret_close_to_close"])
                o2c = float(row["ret_open_to_close"])
                mkt = float(row["mkt_ret"])
                rf = float(row["rf_daily"])
                ciks.add(cik)
                rows_by_date.setdefault(d, {})[cik] = (c2c, o2c, mkt, rf)

        sorted_dates = sorted(rows_by_date.keys())
        n_days = len(sorted_dates)
        mkt_arr = np.zeros(n_days, dtype=np.float64)
        rf_arr = np.zeros(n_days, dtype=np.float64)
        cik_c2c = {c: np.full(n_days, np.nan, dtype=np.float64) for c in ciks}
        cik_o2c = {c: np.full(n_days, np.nan, dtype=np.float64) for c in ciks}

        for idx, d in enumerate(sorted_dates):
            day_map = rows_by_date[d]
            first_vals = next(iter(day_map.values()))
            mkt_arr[idx] = first_vals[2]
            rf_arr[idx] = first_vals[3]
            for cik, vals in day_map.items():
                cik_c2c[cik][idx] = vals[0]
                cik_o2c[cik][idx] = vals[1]

        return cls(
            dates=sorted_dates,
            mkt_ret=mkt_arr,
            rf_daily=rf_arr,
            cik_c2c=cik_c2c,
            cik_o2c=cik_o2c,
        )

    def get_index(self, d: date) -> int | None:
        return self.date_to_idx.get(d)


class MarketModelEstimator:
    """Fits causal pre-event OLS market models and computes CAR/BHAR/SCAR."""

    def __init__(
        self,
        est_start_offset: int = -130,
        est_end_offset: int = -11,
        min_est_obs: int = 60,
        use_open_to_close_on_t0: bool = True,
    ) -> None:
        if est_start_offset >= est_end_offset or est_end_offset >= 0:
            raise ValueError("Estimation window must lie strictly before T0")
        self.est_start_offset = est_start_offset
        self.est_end_offset = est_end_offset
        self.min_est_obs = min_est_obs
        self.use_open_to_close_on_t0 = use_open_to_close_on_t0

    def fit_pre_event(
        self,
        panel: ReturnPanel,
        cik: str,
        event_day_t0: date,
    ) -> MarketModelFit:
        idx0 = panel.get_index(event_day_t0)
        if idx0 is None:
            raise ValueError(f"Event day {event_day_t0} missing from return panel")
        if cik not in panel.cik_c2c:
            raise ValueError(f"CIK {cik} missing from return panel")

        s_idx = idx0 + self.est_start_offset
        e_idx = idx0 + self.est_end_offset + 1  # inclusive of est_end_offset
        if s_idx < 0:
            s_idx = 0

        stock_slice = panel.cik_c2c[cik][s_idx:e_idx]
        mkt_slice = panel.mkt_ret[s_idx:e_idx]
        rf_slice = panel.rf_daily[s_idx:e_idx]

        valid = np.isfinite(stock_slice) & np.isfinite(mkt_slice) & np.isfinite(rf_slice)
        y = stock_slice[valid] - rf_slice[valid]
        x = mkt_slice[valid] - rf_slice[valid]

        n_obs = int(len(x))
        if n_obs < self.min_est_obs:
            raise ValueError(
                f"Insufficient estimation observations ({n_obs} < {self.min_est_obs}) for {cik} @ {event_day_t0}"
            )

        x_bar = float(np.mean(x))
        y_bar = float(np.mean(y))
        dx = x - x_bar
        dy = y - y_bar
        ss_x = float(np.dot(dx, dx))
        if ss_x <= 1e-16:
            beta = 1.0
            alpha = y_bar - beta * x_bar
        else:
            beta = float(np.dot(dx, dy) / ss_x)
            alpha = y_bar - beta * x_bar

        resid = y - (alpha + beta * x)
        ss_res = float(np.dot(resid, resid))
        ss_tot = float(np.dot(dy, dy))
        r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-16 else 0.0
        res_std = math.sqrt(ss_res / max(n_obs - 2, 1))

        return MarketModelFit(
            cik=cik,
            event_day_t0=event_day_t0,
            n_est_days=n_obs,
            alpha=alpha,
            beta=beta,
            residual_std=max(res_std, 1e-6),
            r_squared=r_sq,
            mean_mkt_excess=x_bar,
            ss_mkt_excess=max(ss_x, 1e-12),
        )

    def compute_window_metrics(
        self,
        panel: ReturnPanel,
        fit: MarketModelFit,
        t1: int,
        t2: int,
        entry_phase: str = "OPEN",
    ) -> tuple[float, float, float] | None:
        """Computes (CAR, BHAR, Salinger-Patell SCAR) over [t1, t2] relative to T0."""
        idx0 = panel.get_index(fit.event_day_t0)
        if idx0 is None:
            return None
        start_idx = idx0 + t1
        end_idx = idx0 + t2
        if start_idx < 0 or end_idx >= len(panel.dates):
            return None

        c2c = panel.cik_c2c[fit.cik]
        o2c = panel.cik_o2c[fit.cik]

        realized_rets: list[float] = []
        expected_rets: list[float] = []
        mkt_excess_list: list[float] = []

        for rel_t in range(t1, t2 + 1):
            idx = idx0 + rel_t
            if (
                rel_t == 0
                and entry_phase == "OPEN"
                and self.use_open_to_close_on_t0
                and np.isfinite(o2c[idx])
            ):
                r_i = float(o2c[idx])
            else:
                r_i = float(c2c[idx])
            r_m = float(panel.mkt_ret[idx])
            r_f = float(panel.rf_daily[idx])
            if not (np.isfinite(r_i) and np.isfinite(r_m) and np.isfinite(r_f)):
                return None

            x_t = r_m - r_f
            exp_excess = fit.alpha + fit.beta * x_t
            realized_rets.append(r_i)
            expected_rets.append(r_f + exp_excess)
            mkt_excess_list.append(x_t)

        ar = np.asarray(realized_rets, dtype=np.float64) - np.asarray(expected_rets, dtype=np.float64)
        car = float(np.sum(ar))
        bhar = float(
            np.prod(1.0 + np.asarray(realized_rets, dtype=np.float64))
            - np.prod(1.0 + np.asarray(expected_rets, dtype=np.float64))
        )

        # Salinger (1992) / Campbell-Lo-MacKinlay correlated forecast-error variance over L days
        L = len(realized_rets)
        sum_dx = float(np.sum(np.asarray(mkt_excess_list, dtype=np.float64) - fit.mean_mkt_excess))
        var_factor = L + (L * L) / fit.n_est_days + (sum_dx * sum_dx) / fit.ss_mkt_excess
        scar = car / (fit.residual_std * math.sqrt(max(var_factor, 1e-12)))
        return car, bhar, scar


def summarize_event_group(
    label: str,
    cars: Sequence[float],
    bhars: Sequence[float],
    scars: Sequence[float],
    est_days_list: Sequence[int],
) -> EventGroupStats:
    """Computes Brown-Warner, Patell Z, and Boehmer-Musumeci-Poulsen (BMP) tests."""
    n = len(cars)
    if n == 0:
        raise ValueError(f"Cannot summarize empty event group '{label}'")

    car_arr = np.asarray(cars, dtype=np.float64)
    bhar_arr = np.asarray(bhars, dtype=np.float64)
    scar_arr = np.asarray(scars, dtype=np.float64)

    mean_car = float(np.mean(car_arr))
    median_car = float(np.median(car_arr))
    std_car = float(np.std(car_arr, ddof=1)) if n > 1 else 0.0
    mean_bhar = float(np.mean(bhar_arr))
    win_rate = float(np.mean(car_arr > 0.0))
    mean_scar = float(np.mean(scar_arr))

    if n > 1 and std_car > 1e-12:
        t_cs = mean_car / (std_car / math.sqrt(n))
        p_cs = float(2.0 * stats.t.sf(abs(t_cs), df=n - 1))
    else:
        t_cs, p_cs = 0.0, 1.0

    # Patell Z: under null, SCAR_i ~ t(M_i - 2) with variance (M_i - 2)/(M_i - 4)
    patell_vars = [
        (m - 2.0) / max(m - 4.0, 1.0) for m in est_days_list
    ]
    patell_denom = math.sqrt(sum(patell_vars))
    z_patell = float(np.sum(scar_arr) / patell_denom) if patell_denom > 0 else 0.0
    p_patell = float(2.0 * stats.norm.sf(abs(z_patell)))

    # BMP t-stat: accounts for event-induced variance shift across SCAR_i
    std_scar = float(np.std(scar_arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std_scar > 1e-12:
        t_bmp = mean_scar / (std_scar / math.sqrt(n))
        p_bmp = float(2.0 * stats.t.sf(abs(t_bmp), df=n - 1))
    else:
        t_bmp, p_bmp = 0.0, 1.0

    return EventGroupStats(
        label=label,
        n_events=n,
        mean_car=mean_car,
        median_car=median_car,
        std_car=std_car,
        mean_bhar=mean_bhar,
        win_rate=win_rate,
        mean_scar=mean_scar,
        t_stat_cs=t_cs,
        p_val_cs=p_cs,
        z_stat_patell=z_patell,
        p_val_patell=p_patell,
        t_stat_bmp=t_bmp,
        p_val_bmp=p_bmp,
    )


def fit_hc1_regression(
    events: Sequence[EventAbnormalMetrics],
    target: str = "car_2_20",
) -> RegressionResult:
    """Runs OLS with White HC1 robust standard errors: CAR ~ 1 + SUE + CausalToneZ + RiskDiff."""
    rows: list[list[float]] = []
    y_vals: list[float] = []
    for ev in events:
        val = getattr(ev, target, None)
        if val is None or not np.isfinite(val):
            continue
        rows.append([
            1.0,
            float(ev.sue),
            float(ev.causal_tone_z),
            float(ev.risk_factor_change),
        ])
        y_vals.append(float(val))

    names = ("intercept", "sue", "causal_tone_z", "risk_factor_change")
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    n, k = X.shape
    if n <= k + 1:
        raise ValueError(f"Insufficient observations ({n}) for {k}-parameter regression")

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat

    ss_res = float(np.dot(resid, resid))
    y_dev = y - float(np.mean(y))
    ss_tot = float(np.dot(y_dev, y_dev))
    r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-16 else 0.0
    adj_r_sq = 1.0 - (1.0 - r_sq) * ((n - 1) / (n - k))

    # Overall model F-test
    ss_reg = max(ss_tot - ss_res, 0.0)
    ms_reg = ss_reg / max(k - 1, 1)
    ms_res = ss_res / max(n - k, 1)
    f_stat = ms_reg / ms_res if ms_res > 1e-16 else 0.0
    f_p = float(stats.f.sf(f_stat, dfn=k - 1, dfd=n - k))

    # White HC1 robust covariance: (n / (n - k)) * (X'X)^-1 (X' diag(u^2) X) (X'X)^-1
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov_hc1 = (n / (n - k)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov_hc1), 1e-16))
    t_vals = beta / se
    p_vals = np.array([2.0 * stats.t.sf(abs(float(tv)), df=n - k) for tv in t_vals])

    return RegressionResult(
        target_name=target,
        n_obs=n,
        r_squared=r_sq,
        adj_r_squared=adj_r_sq,
        f_stat=f_stat,
        f_p_val=f_p,
        feature_names=names,
        coefficients=tuple(float(v) for v in beta),
        hc1_std_errors=tuple(float(v) for v in se),
        t_stats=tuple(float(v) for v in t_vals),
        p_values=tuple(float(v) for v in p_vals),
    )


class PEADEventStudyEngine:
    """Orchestrates causal tone scoring, market-model event study, and backtesting."""

    def __init__(
        self,
        ledger: PointInTimeLedger,
        panel: ReturnPanel,
        tone_engine: CausalToneEngine | None = None,
        market_model: MarketModelEstimator | None = None,
        execution_lag_minutes: int = 15,
        moc_cutoff_minutes: int = 5,
        drift_lag_days: int = 2,
    ) -> None:
        self.ledger = ledger
        self.panel = panel
        self.tone_engine = tone_engine or CausalToneEngine()
        self.market_model = market_model or MarketModelEstimator()
        self.execution_lag_minutes = execution_lag_minutes
        self.moc_cutoff_minutes = moc_cutoff_minutes
        self.drift_lag_days = drift_lag_days

    def run_event_study(
        self,
        as_of_dt: datetime | None = None,
    ) -> dict[str, object]:
        schedule = self.ledger.build_event_schedule(
            as_of_dt=as_of_dt,
            include_amendments=False,
            execution_lag_minutes=self.execution_lag_minutes,
            moc_cutoff_minutes=self.moc_cutoff_minutes,
            drift_lag_days=self.drift_lag_days,
        )
        tone_features = self.tone_engine.score_corpus_causally(
            self.ledger,
            as_of_dt=as_of_dt,
            include_amendments=False,
        )
        feat_by_acc: dict[str, CausalToneFeatures] = {
            f.accession_no: f for f in tone_features
        }

        events: list[EventAbnormalMetrics] = []
        for filing, session in schedule:
            feat = feat_by_acc[filing.accession_no]
            if self.panel.get_index(session.event_day_t0) is None:
                continue
            fit = self.market_model.fit_pre_event(
                self.panel,
                cik=filing.cik,
                event_day_t0=session.event_day_t0,
            )
            w_0_1 = self.market_model.compute_window_metrics(
                self.panel, fit, 0, 1, entry_phase=session.entry_phase
            )
            w_2_20 = self.market_model.compute_window_metrics(
                self.panel, fit, 2, 20, entry_phase="CLOSE"
            )
            if w_0_1 is None or w_2_20 is None:
                continue
            w_2_40 = self.market_model.compute_window_metrics(
                self.panel, fit, 2, 40, entry_phase="CLOSE"
            )

            events.append(
                EventAbnormalMetrics(
                    accession_no=filing.accession_no,
                    cik=filing.cik,
                    ticker=feat.ticker,
                    fiscal_period=filing.fiscal_period,
                    acceptance_datetime=filing.acceptance_datetime,
                    event_day_t0=session.event_day_t0,
                    drift_entry_date=session.drift_entry_date,
                    entry_phase=session.entry_phase,
                    sue=float(filing.sue if filing.sue is not None else 0.0),
                    causal_tone_z=feat.causal_tone_z,
                    raw_composite_tone=feat.raw_composite_tone,
                    weighted_net_tone=feat.weighted_net_tone,
                    qa_scripted_divergence=feat.qa_scripted_divergence,
                    delta_tone=feat.delta_tone,
                    risk_factor_change=feat.risk_factor_change,
                    is_warmed_up=feat.is_warmed_up,
                    market_model=fit,
                    car_0_1=w_0_1[0],
                    scar_0_1=w_0_1[2],
                    car_2_20=w_2_20[0],
                    bhar_2_20=w_2_20[1],
                    scar_2_20=w_2_20[2],
                    car_2_40=w_2_40[0] if w_2_40 else None,
                    bhar_2_40=w_2_40[1] if w_2_40 else None,
                    scar_2_40=w_2_40[2] if w_2_40 else None,
                )
            )

        # Assign causal tone buckets using strictly prior historical quantiles
        warmed = [e for e in events if e.is_warmed_up]
        top_bucket: list[EventAbnormalMetrics] = []
        mid_bucket: list[EventAbnormalMetrics] = []
        bot_bucket: list[EventAbnormalMetrics] = []

        prior_raw_pool: list[float] = []
        for e in events:
            if e.is_warmed_up and len(prior_raw_pool) >= self.tone_engine.warmup_min_docs:
                q_low = float(np.quantile(prior_raw_pool, 1.0 / 3.0))
                q_high = float(np.quantile(prior_raw_pool, 2.0 / 3.0))
                if e.raw_composite_tone >= q_high:
                    top_bucket.append(e)
                elif e.raw_composite_tone <= q_low:
                    bot_bucket.append(e)
                else:
                    mid_bucket.append(e)
            prior_raw_pool.append(e.raw_composite_tone)

        group_stats: dict[str, EventGroupStats] = {}
        if events:
            group_stats["all_events_car_2_20"] = summarize_event_group(
                "All Events CAR(2,20)",
                [e.car_2_20 for e in events],
                [e.bhar_2_20 for e in events],
                [e.scar_2_20 for e in events],
                [e.market_model.n_est_days for e in events],
            )
        if top_bucket:
            group_stats["top_tone_tertile_car_2_20"] = summarize_event_group(
                "Top Causal Tone Tertile CAR(2,20)",
                [e.car_2_20 for e in top_bucket],
                [e.bhar_2_20 for e in top_bucket],
                [e.scar_2_20 for e in top_bucket],
                [e.market_model.n_est_days for e in top_bucket],
            )
        if bot_bucket:
            group_stats["bottom_tone_tertile_car_2_20"] = summarize_event_group(
                "Bottom Causal Tone Tertile CAR(2,20)",
                [e.car_2_20 for e in bot_bucket],
                [e.bhar_2_20 for e in bot_bucket],
                [e.scar_2_20 for e in bot_bucket],
                [e.market_model.n_est_days for e in bot_bucket],
            )

        spread_stats: dict[str, float] | None = None
        if len(top_bucket) >= 2 and len(bot_bucket) >= 2:
            top_c = np.array([e.car_2_20 for e in top_bucket])
            bot_c = np.array([e.car_2_20 for e in bot_bucket])
            t_welch, p_welch = stats.ttest_ind(top_c, bot_c, equal_var=False)
            spread_stats = {
                "mean_spread_car_2_20": float(np.mean(top_c) - np.mean(bot_c)),
                "welch_t_stat": float(t_welch),
                "welch_p_val": float(p_welch),
                "n_top": len(top_bucket),
                "n_bottom": len(bot_bucket),
            }

        regression = fit_hc1_regression(warmed if len(warmed) >= 12 else events, target="car_2_20")

        return {
            "events": events,
            "group_stats": group_stats,
            "long_short_spread": spread_stats,
            "sue_controlled_regression": regression,
        }

    def run_calendar_backtest(
        self,
        holding_days: int = 20,
        tx_cost_bps: float = 5.0,
        long_quantile: float = 0.67,
        short_quantile: float = 0.33,
        min_warmup_events: int = 8,
        as_of_dt: datetime | None = None,
    ) -> CalendarBacktestResult:
        """Simulates a zero-lookahead calendar-time beta-hedged long-short portfolio."""
        if not (0.0 < short_quantile < long_quantile < 1.0):
            raise ValueError("Require 0 < short_quantile < long_quantile < 1")
        if holding_days < 1:
            raise ValueError("holding_days must be >= 1")

        schedule = self.ledger.build_event_schedule(
            as_of_dt=as_of_dt,
            include_amendments=False,
            execution_lag_minutes=self.execution_lag_minutes,
            moc_cutoff_minutes=self.moc_cutoff_minutes,
            drift_lag_days=self.drift_lag_days,
        )
        tone_features = self.tone_engine.score_corpus_causally(
            self.ledger,
            as_of_dt=as_of_dt,
            include_amendments=False,
        )
        feat_by_acc = {f.accession_no: f for f in tone_features}

        # Causal signal assignment strictly using prior accepted events
        prior_pool: list[float] = []
        active_cohorts: list[tuple[int, int, str, int, FilingRecord, CausalToneFeatures]] = []

        # Group prior-pool updates by exact acceptance_datetime
        idx = 0
        while idx < len(schedule):
            batch_dt = schedule[idx][0].acceptance_datetime
            batch: list[tuple[FilingRecord, ActionableSession]] = []
            while idx < len(schedule) and schedule[idx][0].acceptance_datetime == batch_dt:
                batch.append(schedule[idx])
                idx += 1

            for filing, session in batch:
                feat = feat_by_acc[filing.accession_no]
                entry_idx = self.panel.get_index(session.drift_entry_date)
                if entry_idx is not None and len(prior_pool) >= min_warmup_events:
                    q_short = float(np.quantile(prior_pool, short_quantile))
                    q_long = float(np.quantile(prior_pool, long_quantile))
                    side = 0
                    if feat.raw_composite_tone >= q_long:
                        side = 1
                    elif feat.raw_composite_tone <= q_short:
                        side = -1
                    if side != 0:
                        exit_idx = min(entry_idx + holding_days - 1, len(self.panel.dates) - 1)
                        if exit_idx >= entry_idx:
                            active_cohorts.append((entry_idx, exit_idx, filing.cik, side, filing, feat))

            for filing, _ in batch:
                prior_pool.append(feat_by_acc[filing.accession_no].raw_composite_tone)

        if not active_cohorts:
            return CalendarBacktestResult(
                holding_days=holding_days,
                tx_cost_bps=tx_cost_bps,
                n_trading_days=0,
                n_active_days=0,
                n_trades=0,
                n_long_trades=0,
                n_short_trades=0,
                cumulative_return=0.0,
                annualized_return=0.0,
                annualized_volatility=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                max_drawdown=0.0,
                calmar_ratio=0.0,
                trade_win_rate=0.0,
                avg_active_positions=0.0,
                total_cost_drag=0.0,
                daily_dates=(),
                daily_returns=(),
                equity_curve=(),
                trades=(),
            )

        first_day_idx = min(c[0] for c in active_cohorts)
        last_day_idx = max(c[1] for c in active_cohorts)
        cost_rate = tx_cost_bps / 10000.0

        daily_dates: list[str] = []
        daily_rets: list[float] = []
        equity_curve: list[float] = []
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        total_cost_drag = 0.0
        active_pos_counts: list[int] = []

        for d_idx in range(first_day_idx, last_day_idx + 1):
            d_obj = self.panel.dates[d_idx]
            daily_dates.append(d_obj.isoformat())

            long_rets: list[float] = []
            short_rets: list[float] = []
            long_cost_events = 0
            short_cost_events = 0

            for entry_i, exit_i, cik, side, _, _ in active_cohorts:
                if entry_i <= d_idx <= exit_i:
                    r = float(self.panel.cik_c2c[cik][d_idx])
                    if not np.isfinite(r):
                        continue
                    is_turnover_day = (d_idx == entry_i) or (d_idx == exit_i)
                    if side == 1:
                        long_rets.append(r)
                        if is_turnover_day:
                            long_cost_events += 1
                    else:
                        short_rets.append(r)
                        if is_turnover_day:
                            short_cost_events += 1

            n_pos = len(long_rets) + len(short_rets)
            active_pos_counts.append(n_pos)
            mkt_r = float(self.panel.mkt_ret[d_idx])

            gross_r = 0.0
            day_cost = 0.0
            if long_rets and short_rets:
                gross_r = 0.5 * (float(np.mean(long_rets)) - float(np.mean(short_rets)))
                day_cost = 0.5 * cost_rate * (
                    (long_cost_events / len(long_rets)) + (short_cost_events / len(short_rets))
                )
            elif long_rets:
                gross_r = 0.5 * (float(np.mean(long_rets)) - mkt_r)
                day_cost = 0.5 * cost_rate * ((long_cost_events / len(long_rets)) + 0.5)
            elif short_rets:
                gross_r = 0.5 * (mkt_r - float(np.mean(short_rets)))
                day_cost = 0.5 * cost_rate * ((short_cost_events / len(short_rets)) + 0.5)

            net_r = gross_r - day_cost
            total_cost_drag += day_cost
            daily_rets.append(net_r)

            equity *= (1.0 + net_r)
            equity_curve.append(equity)
            if equity > peak:
                peak = equity
            dd = (equity - peak) / peak
            if dd < max_dd:
                max_dd = dd

        ret_arr = np.asarray(daily_rets, dtype=np.float64)
        n_days = len(ret_arr)
        n_active_days = int(sum(1 for c in active_pos_counts if c > 0))
        cum_ret = float(equity - 1.0)
        ann_ret = float((equity ** (252.0 / max(n_days, 1))) - 1.0)
        ann_vol = float(np.std(ret_arr, ddof=1) * math.sqrt(252.0)) if n_days > 1 else 0.0
        sharpe = float((np.mean(ret_arr) / np.std(ret_arr, ddof=1)) * math.sqrt(252.0)) if np.std(ret_arr, ddof=1) > 1e-12 else 0.0

        downside = ret_arr[ret_arr < 0.0]
        down_dev = float(np.sqrt(np.mean(downside ** 2)) * math.sqrt(252.0)) if len(downside) > 0 else 0.0
        sortino = float(ann_ret / down_dev) if down_dev > 1e-12 else 0.0
        calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

        trades: list[BacktestTrade] = []
        for entry_i, exit_i, cik, side, filing, feat in active_cohorts:
            seg = self.panel.cik_c2c[cik][entry_i : exit_i + 1]
            mkt_seg = self.panel.mkt_ret[entry_i : exit_i + 1]
            valid = np.isfinite(seg) & np.isfinite(mkt_seg)
            stock_cum = float(np.prod(1.0 + seg[valid]) - 1.0)
            mkt_cum = float(np.prod(1.0 + mkt_seg[valid]) - 1.0)
            # Market-adjusted directional trade excess return
            gross_trade = side * (stock_cum - mkt_cum)
            net_trade = gross_trade - (2.0 * cost_rate)
            trades.append(
                BacktestTrade(
                    accession_no=filing.accession_no,
                    cik=cik,
                    ticker=feat.ticker,
                    side=side,
                    acceptance_datetime=filing.acceptance_datetime,
                    entry_date=self.panel.dates[entry_i],
                    exit_date=self.panel.dates[exit_i],
                    causal_tone_z=feat.causal_tone_z,
                    raw_composite_tone=feat.raw_composite_tone,
                    sue=float(filing.sue if filing.sue is not None else 0.0),
                    gross_return=gross_trade,
                    net_return=net_trade,
                )
            )

        trade_win_rate = float(np.mean([t.net_return > 0.0 for t in trades])) if trades else 0.0
        n_long = sum(1 for t in trades if t.side == 1)
        n_short = sum(1 for t in trades if t.side == -1)

        return CalendarBacktestResult(
            holding_days=holding_days,
            tx_cost_bps=tx_cost_bps,
            n_trading_days=n_days,
            n_active_days=n_active_days,
            n_trades=len(trades),
            n_long_trades=n_long,
            n_short_trades=n_short,
            cumulative_return=cum_ret,
            annualized_return=ann_ret,
            annualized_volatility=ann_vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            calmar_ratio=calmar,
            trade_win_rate=trade_win_rate,
            avg_active_positions=float(np.mean(active_pos_counts)) if active_pos_counts else 0.0,
            total_cost_drag=total_cost_drag,
            daily_dates=tuple(daily_dates),
            daily_returns=tuple(float(x) for x in daily_rets),
            equity_curve=tuple(float(x) for x in equity_curve),
            trades=tuple(trades),
        )
