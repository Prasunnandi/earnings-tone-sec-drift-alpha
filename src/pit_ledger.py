"""Point-in-Time (PiT) Bitemporal SEC EDGAR Ledger and NYSE Trading Calendar.

Guarantees strict zero-lookahead visibility:
1. All filings are indexed by SEC EDGAR ``acceptance_datetime`` (converted to
   ``America/New_York``), never by ``fiscal_period`` or ``period_end_date``.
2. Pre-market, intraday, after-hours, weekend, NYSE holiday, and early-close
   filings are aligned to the earliest physically tradeable market session
   after applying an execution latency buffer.
3. Restatement amendments (``10-Q/A``, ``10-K/A``) supersede base filings ONLY
   for queries where ``as_of_dt >= amendment.acceptance_datetime``.
4. Historical ticker/CIK mapping resolves survivorship-free point-in-time
   symbols as of any query timestamp.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc

STANDARD_OPEN = time(9, 30)
STANDARD_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)


def _easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday using Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Returns the n-th (1-indexed) occurrence of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Returns the last occurrence of weekday (0=Mon..6=Sun) in month."""
    if month == 12:
        next_first = date(year + 1, 1, 1)
    else:
        next_first = date(year, month + 1, 1)
    last_day = next_first - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _observed_nyse_holiday(d: date) -> date | None:
    """Applies NYSE Rule 7.2 holiday observation convention.

    - Sunday holidays are observed on the following Monday.
    - Saturday holidays are observed on the preceding Friday, unless that
      Friday is the end of a yearly accounting period (Dec 31 for Jan 1).
    """
    wd = d.weekday()
    if wd == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    if wd == 5:  # Saturday -> Friday unless Dec 31
        prev_day = d - timedelta(days=1)
        if prev_day.month == 12 and prev_day.day == 31:
            return None
        return prev_day
    return d


class NYSECalendar:
    """Deterministic NYSE trading session, holiday, and early-close calendar."""

    @staticmethod
    @lru_cache(maxsize=64)
    def holidays_for_year(year: int) -> frozenset[date]:
        holidays: set[date] = set()

        # Fixed-date holidays with NYSE observed logic
        fixed_dates = [
            date(year, 1, 1),    # New Year's Day
            date(year, 7, 4),    # Independence Day
            date(year, 12, 25),  # Christmas Day
        ]
        if year >= 2022:
            fixed_dates.append(date(year, 6, 19))  # Juneteenth

        for raw_d in fixed_dates:
            obs = _observed_nyse_holiday(raw_d)
            if obs is not None and obs.year == year:
                holidays.add(obs)
        # Handle Jan 1 of next year if observed on Dec 31? (NYSE skips Dec 31, so no-op)

        # Floating Monday / Thursday holidays + Good Friday
        holidays.add(_nth_weekday_of_month(year, 1, 0, 3))    # MLK Jr. Day
        holidays.add(_nth_weekday_of_month(year, 2, 0, 3))    # Presidents' Day
        holidays.add(_easter_sunday(year) - timedelta(days=2))  # Good Friday
        holidays.add(_last_weekday_of_month(year, 5, 0))      # Memorial Day
        holidays.add(_nth_weekday_of_month(year, 9, 0, 1))    # Labor Day
        holidays.add(_nth_weekday_of_month(year, 11, 3, 4))   # Thanksgiving

        return frozenset(holidays)

    @staticmethod
    @lru_cache(maxsize=64)
    def early_close_days_for_year(year: int) -> frozenset[date]:
        holidays = NYSECalendar.holidays_for_year(year)
        early: set[date] = set()

        # July 3rd (if Mon-Thu and not already a holiday)
        july3 = date(year, 7, 3)
        if july3.weekday() < 4 and july3 not in holidays:
            early.add(july3)

        # Black Friday (Friday after 4th Thursday of November)
        thanksgiving = _nth_weekday_of_month(year, 11, 3, 4)
        black_friday = thanksgiving + timedelta(days=1)
        if black_friday not in holidays:
            early.add(black_friday)

        # Christmas Eve (Dec 24 if Mon-Thu and not already a holiday)
        dec24 = date(year, 12, 24)
        if dec24.weekday() < 4 and dec24 not in holidays:
            early.add(dec24)

        return frozenset(early)

    def is_trading_day(self, d: date) -> bool:
        if d.weekday() >= 5:
            return False
        return d not in self.holidays_for_year(d.year)

    def is_early_close(self, d: date) -> bool:
        return self.is_trading_day(d) and d in self.early_close_days_for_year(d.year)

    def market_open_time(self, d: date) -> time:
        if not self.is_trading_day(d):
            raise ValueError(f"{d} is not an NYSE trading day")
        return STANDARD_OPEN

    def market_close_time(self, d: date) -> time:
        if not self.is_trading_day(d):
            raise ValueError(f"{d} is not an NYSE trading day")
        return EARLY_CLOSE if self.is_early_close(d) else STANDARD_CLOSE

    def next_trading_day(self, d: date) -> date:
        cur = d + timedelta(days=1)
        while not self.is_trading_day(cur):
            cur += timedelta(days=1)
        return cur

    def on_or_next_trading_day(self, d: date) -> date:
        return d if self.is_trading_day(d) else self.next_trading_day(d)

    def prev_trading_day(self, d: date) -> date:
        cur = d - timedelta(days=1)
        while not self.is_trading_day(cur):
            cur -= timedelta(days=1)
        return cur

    def add_trading_days(self, d: date, offset: int) -> date:
        cur = self.on_or_next_trading_day(d) if offset >= 0 else d
        if offset == 0:
            return cur
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_trading_day(cur):
                remaining -= 1
        return cur

    def trading_days_between(self, start: date, end: date) -> list[date]:
        if end < start:
            return []
        days: list[date] = []
        cur = start
        while cur <= end:
            if self.is_trading_day(cur):
                days.append(cur)
            cur += timedelta(days=1)
        return days

    def align_acceptance_to_actionable_session(
        self,
        acceptance_dt: datetime,
        execution_lag_minutes: int = 15,
        moc_cutoff_minutes: int = 5,
        drift_lag_days: int = 2,
    ) -> ActionableSession:
        """Maps an SEC EDGAR acceptance timestamp to the earliest tradeable session.

        Ensures zero lookahead by accounting for NYSE market hours, execution
        ingestion latency, Market-On-Close (MOC) cutoff, weekends, holidays,
        and early-close half-days.
        """
        if acceptance_dt.tzinfo is None:
            raise ValueError("acceptance_datetime must be timezone-aware")
        if execution_lag_minutes < 0 or moc_cutoff_minutes < 0:
            raise ValueError("latency and cutoff minutes must be non-negative")

        dt_et = acceptance_dt.astimezone(NY_TZ)
        d = dt_et.date()
        ready_dt = dt_et + timedelta(minutes=execution_lag_minutes)

        if not self.is_trading_day(d):
            t0 = self.next_trading_day(d)
            phase = "OPEN"
            earliest_dt = datetime.combine(t0, STANDARD_OPEN, tzinfo=NY_TZ)
            regime = "non_trading_day"
        else:
            open_dt = datetime.combine(d, STANDARD_OPEN, tzinfo=NY_TZ)
            close_dt = datetime.combine(d, self.market_close_time(d), tzinfo=NY_TZ)
            moc_cutoff_dt = close_dt - timedelta(minutes=moc_cutoff_minutes)

            if dt_et < open_dt:
                regime = "pre_market"
                if ready_dt <= open_dt:
                    t0 = d
                    phase = "OPEN"
                    earliest_dt = open_dt
                elif ready_dt <= moc_cutoff_dt:
                    t0 = d
                    phase = "CLOSE"
                    earliest_dt = close_dt
                else:
                    t0 = self.next_trading_day(d)
                    phase = "OPEN"
                    earliest_dt = datetime.combine(t0, STANDARD_OPEN, tzinfo=NY_TZ)
            elif dt_et < close_dt:
                regime = "intraday"
                if ready_dt <= moc_cutoff_dt:
                    t0 = d
                    phase = "CLOSE"
                    earliest_dt = close_dt
                else:
                    t0 = self.next_trading_day(d)
                    phase = "OPEN"
                    earliest_dt = datetime.combine(t0, STANDARD_OPEN, tzinfo=NY_TZ)
            else:
                regime = "after_hours"
                t0 = self.next_trading_day(d)
                phase = "OPEN"
                earliest_dt = datetime.combine(t0, STANDARD_OPEN, tzinfo=NY_TZ)

        drift_entry = self.add_trading_days(t0, drift_lag_days)
        return ActionableSession(
            acceptance_et=dt_et,
            session_regime=regime,
            event_day_t0=t0,
            entry_phase=phase,
            earliest_trade_dt_et=earliest_dt,
            drift_entry_date=drift_entry,
        )


@dataclass(frozen=True)
class ActionableSession:
    """Actionable trading alignment derived strictly from EDGAR acceptance time."""

    acceptance_et: datetime
    session_regime: str
    event_day_t0: date
    entry_phase: str
    earliest_trade_dt_et: datetime
    drift_entry_date: date


@dataclass(frozen=True)
class TickerMapping:
    """Bitemporal CIK-to-ticker record preventing survivorship & rename leakage."""

    cik: str
    ticker: str
    company_name: str
    sector: str
    valid_from: datetime
    valid_to: datetime | None = None

    def matches(self, cik: str, as_of_dt: datetime) -> bool:
        if self.cik != cik:
            return False
        if as_of_dt < self.valid_from:
            return False
        if self.valid_to is not None and as_of_dt >= self.valid_to:
            return False
        return True


@dataclass(frozen=True)
class FilingRecord:
    """Single immutable SEC EDGAR filing snapshot."""

    accession_no: str
    cik: str
    ticker_at_filing: str
    sector: str
    form_type: str
    fiscal_period: str
    period_end_date: date
    acceptance_datetime: datetime
    sections: dict[str, str]
    amends_accession: str | None = None
    eps_actual: float | None = None
    eps_consensus: float | None = None
    eps_std: float | None = None

    @property
    def base_form_family(self) -> str:
        return self.form_type[:-2] if self.form_type.endswith("/A") else self.form_type

    @property
    def is_amendment(self) -> bool:
        return self.form_type.endswith("/A") or self.amends_accession is not None

    @property
    def sue(self) -> float | None:
        if self.eps_actual is None or self.eps_consensus is None:
            return None
        denom = max(float(self.eps_std or 0.02), 1e-4)
        return (self.eps_actual - self.eps_consensus) / denom

    @property
    def full_text(self) -> str:
        return "\n".join(v for _, v in sorted(self.sections.items()) if v)

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.cik, self.fiscal_period, self.base_form_family)


def parse_iso_datetime(value: str) -> datetime:
    """Parses ISO-8601 timestamp string and ensures timezone awareness."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC_TZ)
    return dt


class PointInTimeLedger:
    """Bitemporal ledger enforcing causal as-of access over SEC EDGAR filings."""

    def __init__(
        self,
        filings: Iterable[FilingRecord],
        security_master: Sequence[TickerMapping] = (),
        calendar: NYSECalendar | None = None,
    ) -> None:
        self.calendar = calendar or NYSECalendar()
        self.security_master = list(security_master)
        ordered = sorted(
            filings,
            key=lambda f: (f.acceptance_datetime.astimezone(UTC_TZ), f.accession_no),
        )
        for f in ordered:
            if f.acceptance_datetime.tzinfo is None:
                raise ValueError(f"Filing {f.accession_no} missing timezone on acceptance_datetime")
            acc_date_et = f.acceptance_datetime.astimezone(NY_TZ).date()
            if acc_date_et < f.period_end_date:
                raise ValueError(
                    f"Corrupted filing {f.accession_no}: acceptance {acc_date_et} precedes period_end {f.period_end_date}"
                )
        self._filings: list[FilingRecord] = ordered
        self._by_accession: dict[str, FilingRecord] = {f.accession_no: f for f in ordered}

    @classmethod
    def from_json(cls, path: str | Path) -> PointInTimeLedger:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        mappings: list[TickerMapping] = []
        for item in payload.get("security_master", []):
            mappings.append(
                TickerMapping(
                    cik=str(item["cik"]).zfill(10),
                    ticker=item["ticker"],
                    company_name=item.get("company_name", item["ticker"]),
                    sector=item.get("sector", "Unknown"),
                    valid_from=parse_iso_datetime(item["valid_from"]),
                    valid_to=parse_iso_datetime(item["valid_to"]) if item.get("valid_to") else None,
                )
            )
        filings: list[FilingRecord] = []
        for row in payload["filings"]:
            filings.append(
                FilingRecord(
                    accession_no=row["accession_no"],
                    cik=str(row["cik"]).zfill(10),
                    ticker_at_filing=row["ticker"],
                    sector=row.get("sector", "Unknown"),
                    form_type=row["form_type"],
                    fiscal_period=row["fiscal_period"],
                    period_end_date=date.fromisoformat(row["period_end_date"]),
                    acceptance_datetime=parse_iso_datetime(row["acceptance_datetime"]),
                    amends_accession=row.get("amends_accession"),
                    eps_actual=row.get("eps_actual"),
                    eps_consensus=row.get("eps_consensus"),
                    eps_std=row.get("eps_std"),
                    sections=dict(row.get("sections", {})),
                )
            )
        return cls(filings=filings, security_master=mappings)

    @property
    def all_filings(self) -> list[FilingRecord]:
        return list(self._filings)

    def resolve_ticker_at(self, cik: str, as_of_dt: datetime) -> str | None:
        norm_cik = str(cik).zfill(10)
        for m in self.security_master:
            if m.matches(norm_cik, as_of_dt):
                return m.ticker
        # Fallback: latest filing strictly <= as_of_dt
        visible = [
            f for f in self._filings
            if f.cik == norm_cik and f.acceptance_datetime <= as_of_dt
        ]
        return visible[-1].ticker_at_filing if visible else None

    def snapshot_as_of(
        self,
        as_of_dt: datetime,
        resolve_amendments: bool = True,
        cik: str | None = None,
    ) -> list[FilingRecord]:
        """Returns filings strictly visible on or before ``as_of_dt``."""
        if as_of_dt.tzinfo is None:
            raise ValueError("as_of_dt must be timezone-aware")

        norm_cik = str(cik).zfill(10) if cik is not None else None
        visible = [
            f for f in self._filings
            if f.acceptance_datetime <= as_of_dt
            and (norm_cik is None or f.cik == norm_cik)
        ]
        if not resolve_amendments:
            return visible

        # Supersede original filings only if an amendment was already accepted <= as_of_dt
        superseded: set[str] = {
            f.amends_accession for f in visible if f.amends_accession is not None
        }
        latest_by_key: dict[tuple[str, str, str], FilingRecord] = {}
        for f in visible:
            if f.accession_no in superseded:
                continue
            key = f.canonical_key()
            prev = latest_by_key.get(key)
            if prev is None or f.acceptance_datetime >= prev.acceptance_datetime:
                latest_by_key[key] = f

        return sorted(
            latest_by_key.values(),
            key=lambda f: (f.acceptance_datetime.astimezone(UTC_TZ), f.accession_no),
        )

    def prior_filing_for(
        self,
        filing: FilingRecord,
        as_of_dt: datetime | None = None,
        exclude_same_period: bool = True,
    ) -> FilingRecord | None:
        """Finds the most recent prior filing for the same CIK strictly before ``filing``.

        Never leaks amendments or filings accepted after ``filing.acceptance_datetime``
        (or after ``as_of_dt`` if specified).
        """
        cutoff = filing.acceptance_datetime
        if as_of_dt is not None and as_of_dt < cutoff:
            cutoff = as_of_dt

        # Snapshot strictly BEFORE filing's acceptance timestamp
        candidates = [
            f for f in self._filings
            if f.cik == filing.cik
            and f.acceptance_datetime < cutoff
            and (not exclude_same_period or f.fiscal_period < filing.fiscal_period)
        ]
        if not candidates:
            return None

        # Resolve prior amendments strictly as of `cutoff` (excluding future amendments)
        superseded = {c.amends_accession for c in candidates if c.amends_accession}
        active = [c for c in candidates if c.accession_no not in superseded]
        return active[-1] if active else candidates[-1]

    def build_event_schedule(
        self,
        as_of_dt: datetime | None = None,
        include_amendments: bool = False,
        execution_lag_minutes: int = 15,
        moc_cutoff_minutes: int = 5,
        drift_lag_days: int = 2,
    ) -> list[tuple[FilingRecord, ActionableSession]]:
        """Builds chronologically ordered event schedule with actionable dates."""
        if as_of_dt is not None:
            filings = self.snapshot_as_of(
                as_of_dt,
                resolve_amendments=include_amendments,
            )
        else:
            filings = list(self._filings)

        schedule: list[tuple[FilingRecord, ActionableSession]] = []
        for f in filings:
            if not include_amendments and f.is_amendment:
                continue
            session = self.calendar.align_acceptance_to_actionable_session(
                f.acceptance_datetime,
                execution_lag_minutes=execution_lag_minutes,
                moc_cutoff_minutes=moc_cutoff_minutes,
                drift_lag_days=drift_lag_days,
            )
            schedule.append((f, session))
        return schedule
