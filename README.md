# Lookahead-Free Point-in-Time SEC EDGAR & Tone NLP

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![Point-in-Time](https://img.shields.io/badge/Lookahead-Zero%20Leakage%20Verified-166534)
![Track](https://img.shields.io/badge/Track-Quant%20NLP%20%26%20Alt--Data-1E3A8A)

A production-grade quantitative NLP and alt-data event study engine for **Point-in-Time (PiT) SEC EDGAR filings** (`10-K`, `10-Q`, `8-K`, `10-Q/A`) and **Post-Earnings Announcement Drift (PEAD)** portfolio simulation.

Every component—from NYSE holiday/MOC session alignment and bitemporal `10-Q/A` restatement visibility to expanding-window Loughran-McDonald TF-IDF weighting, prior-period Risk-Factor cosine diffs, cross-sectional Z-score normalization, pre-event market-model estimation, and calendar-time quantile selection—is **strictly causal** and invariant under arbitrary adversarial perturbations to future filings and prices.

---

## Architecture

```
+-----------------------------------------------------------------------+
|                  SEC EDGAR Bitemporal Filing Stream                    |
|   accession_no | CIK | acceptance_datetime | amends | multi-sections   |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                1. PointInTimeLedger & NYSECalendar                     |
|  - Strict cutoff filter: acceptance_datetime <= as_of_dt              |
|  - Restatement resolution: 10-Q/A supersedes 10-Q only post-filing    |
|  - Security master: historical CIK -> Ticker mapping (SQ -> XYZ)      |
|  - Session alignment: pre-market / intraday / MOC cutoff / after-hrs  |
|    & NYSE holidays / early closes -> T0 (open/close) & T0+2 drift     |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|              2. CausalToneEngine (Zero-Lookahead NLP)                  |
|  - Multi-word financial phrases (margin expansion, material weakness) |
|  - Clause-bounded De Morgan negation scope ("no X or Y" vs ", but")   |
|  - Section weights (Q&A 0.35, MD&A 0.30, 8-K 0.25, Risk Factors 0.10) |
|  - Expanding causal DF/IDF updated strictly AFTER timestamp batch t   |
|  - Prior-filing cosine diff (Lazy Prices Risk-Factor & MD&A delta)    |
|  - Expanding cross-sectional Z-score standardization (no future leak) |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|           3. PEADEventStudyEngine & Calendar Backtester                |
|  - Pre-event OLS Market Model strictly on [-130, -11] trading days    |
|  - CAR, BHAR, and Salinger-Patell SCAR on [0,+1] & [+2,+20] windows   |
|  - Patell Z & Boehmer-Musumeci-Poulsen (BMP) cross-sectional t-stat   |
|  - White HC1 multivariate regression: CAR(2,20) ~ SUE + Tone + Risk   |
|  - Beta-hedged calendar-time L/S drift portfolio w/ causal quantiles  |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                  4. FastAPI Service & CLI Runner                       |
|  GET /health | POST /pit/snapshot | POST /nlp/score-text              |
|  GET /events/pead-study | POST /backtest/calendar-portfolio           |
+-----------------------------------------------------------------------+
```

---

## Mathematical Formulation

### 1. Point-in-Time Market Session Alignment
A filing accepted by SEC EDGAR at timestamp $t_{\text{acc}}$ (converted to `America/New_York`) becomes actionable after ingestion/execution latency $\Delta_{\text{exec}}$ (default `15 min`), subject to NYSE regular close $C_d \in \{\text{16:00}, \text{13:00}\}$ on trading day $d$ and Market-on-Close cutoff $\Delta_{\text{MOC}} = \text{5 min}$:

$$T_0(t_{\text{acc}}) = \begin{cases}
d, & \text{if } d \in \mathcal{T}_{\text{NYSE}} \land t_{\text{acc}} + \Delta_{\text{exec}} \le C_d - \Delta_{\text{MOC}} \\
\text{next}_{\mathcal{T}}(d), & \text{otherwise}
\end{cases}$$

To strictly separate initial announcement repricing $[0, +1]$ from true **Post-Earnings Announcement Drift (PEAD)**, drift portfolio entry occurs at $T_{\text{drift}} = T_0 + 2$ trading days.

### 2. Clause-Bounded Negation & Causal LM TF-IDF
For each section $s$, effective positive and negative counts adjust for negation triggers (`not`, `no`, `without`, `unable`, `mitigated`) within a clause-bounded window (De Morgan propagation across `or`/`nor`, hard reset at `.`, `;`, `,`, `but`, `however`, and non-disjunctive `and`):

$$\text{Tone}_{s} = \frac{N^+_{\text{eff}}(s) - N^-_{\text{eff}}(s)}{N^+_{\text{eff}}(s) + N^-_{\text{eff}}(s) + 1}$$

Before document $d_t$ enters the corpus at `acceptance_datetime`, causal sublinear TF-IDF weights use strictly prior document counts $N_{<t}$ and document frequencies $\text{df}_{<t}(w)$:

$$w_{w, d_t} = \frac{1 + \log(\text{tf}_{w, d_t})}{1 + \log(\bar{L}_{d_t})} \cdot \left[ \log\left(\frac{N_{<t} + 1}{\text{df}_{<t}(w) + 1}\right) + 1 \right]$$

Cross-quarter textual innovation ("Lazy Prices") measures cosine dissimilarity against the firm's strictly prior accepted filing $d_{t-1}$:

$$\Delta\text{Risk}_{i,t} = 1 - \frac{\mathbf{v}_{\text{Risk},t} \cdot \mathbf{v}_{\text{Risk},t-1}}{\|\mathbf{v}_{\text{Risk},t}\|_2 \|\mathbf{v}_{\text{Risk},t-1}\|_2}$$

### 3. Pre-Event Market Model, Salinger-Patell SCAR & BMP Test
Over the strictly pre-event estimation window $\tau \in [T_0 - 130, T_0 - 11]$ ($M_i = 120$ days):

$$R_{i,\tau} - R_{f,\tau} = \hat{\alpha}_i + \hat{\beta}_i (R_{m,\tau} - R_{f,\tau}) + \hat{\varepsilon}_{i,\tau}, \qquad s_i = \sqrt{\frac{1}{M_i - 2}\sum_{\tau} \hat{\varepsilon}_{i,\tau}^2}$$

Cumulative Abnormal Return and Buy-and-Hold Abnormal Return over $[t_1, t_2]$ ($L = t_2 - t_1 + 1$):

$$\text{CAR}_i(t_1, t_2) = \sum_{t=t_1}^{t_2} \left[R_{i,t} - R_{f,t} - (\hat{\alpha}_i + \hat{\beta}_i(R_{m,t} - R_{f,t}))\right]$$

$$\text{BHAR}_i(t_1, t_2) = \prod_{t=t_1}^{t_2}(1 + R_{i,t}) - \prod_{t=t_1}^{t_2}\left(1 + R_{f,t} + \hat{\alpha}_i + \hat{\beta}_i(R_{m,t} - R_{f,t})\right)$$

Accounting for correlated forecast errors across event-window days sharing $(\hat{\alpha}_i, \hat{\beta}_i)$ (Salinger 1992 / Campbell-Lo-MacKinlay):

$$\text{SCAR}_i(t_1, t_2) = \frac{\text{CAR}_i(t_1, t_2)}{s_i \sqrt{L + \frac{L^2}{M_i} + \frac{\left(\sum_{t=t_1}^{t_2}(x_t - \bar{x}_{\text{est}})\right)^2}{\sum_{\tau}(x_\tau - \bar{x}_{\text{est}})^2}}}$$

To guard against event-induced variance clustering, hypothesis testing reports both Patell $Z$ and Boehmer-Musumeci-Poulsen ($t_{\text{BMP}}$):

$$t_{\text{BMP}} = \frac{\overline{\text{SCAR}}}{\sqrt{\frac{1}{N(N-1)} \sum_{i=1}^N (\text{SCAR}_i - \overline{\text{SCAR}})^2}}$$

Incremental tone alpha orthogonal to accounting Standardized Unexpected Earnings ($\text{SUE}_i = (\text{EPS}_i - \mathbb{E}[\text{EPS}_i]) / \sigma_{\text{EPS},i}$) is tested via White HC1 heteroskedasticity-robust OLS:

$$\text{CAR}_i(2, 20) = \gamma_0 + \gamma_1 \text{SUE}_i + \gamma_2 \text{CausalToneZ}_i + \gamma_3 \Delta\text{Risk}_{i,t} + \eta_i$$

---

## Dataset Schema

### `data/edgar_pit_filings.json`
Contains `security_master` (8 CIKs with historical `valid_from` / `valid_to` ticker lineage, including `0001512673` transitioning `SQ -> XYZ` on `2024-06-03`) and **66 SEC EDGAR records** (`64` quarterly `10-Q`/`10-K` filings across `2023Q1`–`2024Q4` plus `2` delayed `10-Q/A` restatement amendments):
- `accession_no`: Unique SEC EDGAR accession identifier
- `cik`: 10-digit zero-padded Central Index Key
- `ticker` / `sector`: Point-in-time symbol and GICS sector
- `form_type`: `10-Q`, `10-K`, or `10-Q/A`
- `fiscal_period` & `period_end_date`: Accounting reporting period
- `acceptance_datetime`: Timezone-aware EDGAR acceptance timestamp (`America/New_York`)
- `amends_accession`: Original accession superseded by `10-Q/A`
- `eps_actual`, `eps_consensus`, `eps_std`: Inputs for accounting SUE
- `sections`: `item_2_02_release`, `item_7_mda`, `qa_transcript`, `item_1a_risk_factors`

### `data/market_returns.csv`
**5,856 aligned rows** (`732` NYSE trading days from `2022-07-01` to `2025-05-30` across 8 CIKs):
- `date`, `cik`, `ticker`, `ret_close_to_close`, `ret_open_to_close`, `mkt_ret`, `rf_daily`

---

## Quickstart

### 1. Run Automated Verification & Benchmark CLI
```bash
pip install -r requirements.txt

# Run full unit, econometric, API, and bitwise zero-lookahead invariance tests
python -B tests/test_core.py

# Run deterministic end-to-end event study & calendar portfolio benchmark
python -B -m src.api --run-benchmark
```

### 2. Launch FastAPI Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Or via Docker Compose:
```bash
docker compose up --build
```

Example API call (Point-in-Time snapshot before `CAT 2023Q3 10-Q/A`):
```bash
curl -X POST http://localhost:8000/pit/snapshot \
  -H "Content-Type: application/json" \
  -d '{"as_of_datetime": "2023-11-10T16:00:00-05:00", "resolve_amendments": true}'
```

---

## Benchmark Summary

Measured directly via `python -B -m src.api --run-benchmark` on the `66`-filing (`64` base events + `2` `10-Q/A` amendments) dataset over `732` NYSE trading days:

| Metric | Observed Result |
| :--- | :--- |
| **Top Causal Tone Tertile `CAR(2,20)`** ($n = 23$) | **+2.97%** (`+3.15%` BHAR, `69.6%` win rate, Patell $Z = 2.49$, $p = 0.0129$) |
| **Bottom Causal Tone Tertile `CAR(2,20)`** ($n = 26$) | **-2.86%** (`-2.89%` BHAR, `42.3%` win rate, BMP $t = -2.81$, $p = 0.0094$) |
| **Top-Minus-Bottom Drift Spread `CAR(2,20)`** | **+5.83%** (Welch $t = 2.89$, $p = 0.0062$) |
| **SUE-Controlled HC1 Alpha (`causal_tone_z` slope)** | **+0.0218** per $1\sigma$ (`HC1 t = 2.60`, $p = 0.0119$, $n = 58$ warmed-up events) |
| **Calendar-Time L/S Backtest ($H = 20$d, 5 bps/side)** | `47` trades (`21` L / `26` S), `68.1%` win rate |
| **Annualized Return / Volatility** | **+13.40%** / **6.56%** (Cumulative: `+22.94%`) |
| **Sharpe / Sortino / Calmar / Max DD** | **1.95** / **1.64** / **3.40** / **-3.94%** |
