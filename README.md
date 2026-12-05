# LBO Analytics Dashboard

**AI-Powered Leveraged Buyout Analysis**

A machine learning-based financial forecasting and leveraged buyout (LBO) valuation framework combining Long Short-Term Memory (LSTM) networks, Ridge Regression and a shared differentiable financial engine with an interactive Streamlit dashboard.

## 1. Project Overview

The platform supports historical financial analysis, two-year operating forecasts, hypothetical acquisition valuation, scenario analysis and credit diagnostics. LSTM is the primary forecasting model; Ridge Regression provides a regularized linear benchmark.

## 2. Research Objective

Investigate the application of LSTM networks to financial forecasting and LBO valuation, comparing their operating forecasts and valuation feasibility against a traditional linear approach.

## 3. Dataset and Company Universe

| Category | Companies |
|---|---:|
| Total historical company datasets | 1,273 |
| Eligible for model inputs | 312 |
| Original screened LBO candidates | 132 |
| Additional eligible companies | 180 |
| Ineligible companies | 961 |
| Input eligibility rate | 24.51% |

Historical quarterly financial variables include revenue, EBITDA, capital expenditure (CapEx), change in net working capital (NWC), and depreciation and amortization (D&A). The LSTM additionally incorporates macroeconomic features: interest rates, credit spreads, CPI and industrial production.

Financial data originates from SimFin and university-provided datasets; macroeconomic series are sourced from FRED. Applicable source attribution and redistribution terms remain in effect.

The current input pipeline requires at least 20 valid aligned historical quarters, finite model inputs and positive entry EBITDA. The latest eight aligned quarters are used for forecasting. Eligibility does not establish acquisition suitability or forecast accuracy.

The original screening universe is preserved separately. Additional eligible companies do not receive fabricated screening scores; unavailable screening metrics are displayed as N/A.

## 4. Model Architecture

- **LSTM:** learns temporal relationships from historical financial and macroeconomic inputs and generates two-year operating forecasts.
- **Ridge Regression:** generates operating forecasts from historical financial inputs as a linear benchmark.
- **Shared LBO engine:** translates both models' forecasts into hypothetical acquisition cash flows and equity returns using consistent financial mechanics.

The models use different input feature sets, limiting direct comparisons of architecture alone.

## 5. Financial Engine

The PyTorch-based differentiable LBO engine calculates acquisition enterprise value, initial debt and equity, interest, taxes, net income, free cash flow, mandatory principal repayments, optional cash sweeps, retained cash, exit enterprise value, exit equity, IRR and MOIC.

Interest is modeled using average beginning and ending debt balances through an iterative solver. The engine tracks operating cash shortfalls and missed mandatory repayments. Valuations are withheld when forecasts fail implemented economic plausibility or financial feasibility checks.

Default assumptions:

| Assumption | Value |
|---|---:|
| Entry EV / EBITDA | 10x |
| Initial debt / EBITDA | 3x |
| Holding period | 2 years |
| Corporate tax | 25% |
| Mandatory annual amortization | 5% of initial debt, limited by outstanding debt |

Interest rates are derived from historical macroeconomic inputs. Exit multiples follow the respective model assumptions. Entry and debt multiples are adjustable in the dashboard.

## 6. Interactive Dashboard

| Module | Functionality |
|---|---|
| Overview | Historical financial metrics, screening score, investment highlights and acquisition structure |
| Screening | Company universe statistics, original LBO candidate filters and dataset exports |
| Forecasts | Historical trends, two-year operating forecasts and EBITDA margins |
| LBO Model | Annual financial statement, debt schedule, cash flow and funding diagnostics |
| Returns | Equity value creation waterfall, return targets and entry/exit multiple sensitivity |
| Scenarios | Bull/base/bear stress tests and leverage sensitivity for both models |
| Risk | Annual credit analysis, DSCR, interest coverage, leverage and funding shortfalls |
| Model Comparison | Side-by-side returns, operating forecasts and forecast differences |
| Research | Historical validation errors, original and expanded valuation coverage, methodology and limitations |

The sidebar supports three company filters: all 312 eligible companies, 132 screened candidates, and 180 additional eligible companies. Selected tables and analyses can be exported as CSV files.

## 7. Historical Validation Results

Mean Absolute Error (MAE), based on 293 historical validation samples. Lower is better.

| Metric | Ridge | LSTM |
|---|---:|---:|
| Revenue | 2,614.61 | **1,739.48** |
| EBITDA | 780.70 | **610.08** |
| CapEx | **223.77** | 482.99 |
| NWC ratio (percentage points) | **7.22** | 10.11 |
| D&A | **84.86** | 364.43 |

Financial amounts are in USD millions. NWC ratio MAE is expressed here in percentage points (original fractional errors: 0.07218 and 0.10113).

LSTM achieves lower validation MAE for revenue and EBITDA; Ridge achieves lower MAE for CapEx, NWC ratio and D&A.

## 8. Valuation Coverage

Fixed benchmark assumptions: 10x entry EV/EBITDA, 3x initial debt/EBITDA and a two-year holding period. The original benchmark records a 10x exit multiple; the expanded evaluation uses the respective model exit assumptions. These recorded results are independent of current sidebar settings.

### Original screened universe

| Metric | Ridge | LSTM |
|---|---:|---:|
| Companies evaluated | 132 | 132 |
| Valid valuations | 129 | 30 |
| Forecast rejected | 1 | 6 |
| Financial distress | 2 | 96 |
| Valuation coverage | 97.73% | 22.73% |

### Expanded eligible universe

| Metric | Ridge | LSTM |
|---|---:|---:|
| Companies evaluated | 312 | 312 |
| Valid valuations | 278 | 72 |
| Forecast rejected | 1 | 29 |
| Financial distress | 33 | 211 |
| Valuation coverage | 89.10% | 23.08% |

All 312 company evaluations completed without unexpected backend runtime errors in the recorded local test. The expanded universe includes the original screened candidates and is not an independent holdout sample.

Valuation coverage measures acceptance by the implemented checks, not forecasting or valuation accuracy. Financial distress refers to the hypothetical acquisition, not the actual company.

## 9. Demonstration Scenarios

At 10x entry and 3x initial debt multiples:

| Company | Model | Projected IRR | Projected MOIC |
|---|---|---:|---:|
| VEEV (screened) | Ridge | 30.42% | 1.70x |
| VEEV (screened) | LSTM | 3.86% | 1.08x |
| AAPL (additional eligible) | Ridge | 14.24% | 1.30x |
| AAPL (additional eligible) | LSTM | 2.85% | 1.06x |

Both models pass the implemented checks for these demonstration scenarios. These are hypothetical transactions, not actual acquisition returns or evidence that the companies can be acquired on the modeled terms.

## 10. Project Structure

```text
lbo-analytics/
├── .streamlit/
│   └── config.toml
├── Data/
│   ├── raw/
│   │   ├── companies/
│   │   └── macro/
│   └── processed/
│       ├── screened_lbo_candidates.csv
│       ├── eligible_companies.csv
│       └── rejected_companies.csv
├── models/
│   ├── best_lbo_forecaster.pt
│   └── ridge_financial_model.joblib
├── src/
│   ├── data_loader.py
│   ├── lstm_model.py
│   ├── lbo_engine.py
│   ├── predictor.py
│   ├── train_ridge.py
│   ├── train_ridge_financial.py
│   └── validate_universe.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

This is the intended deployment structure. Original SimFin extracts, training tensors, legacy model artifacts, research notebook, local environments and backups are excluded. The deployment package supports inference; full training reproduction may require excluded research materials.

## 11. Installation

Tested Windows development environment: Python 3.13.7, PyTorch 2.15.0 CPU, Streamlit 1.68.0, pandas 3.1.2, NumPy 2.5.5 and scikit-learn 1.9.1.

Clone the repository (access is required while private):

```bash
git clone https://github.com/irfanullak2/lbo-analytics.git
cd lbo-analytics
python -m venv .venv
```

Activate on Windows CMD:

```cmd
.venv\Scripts\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install and check dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The application requires the supplied historical data, eligible company list and trained model files. A clean Windows environment installation was successfully tested before the universe expansion; Linux compatibility remains to be verified.

## 12. Running and Deployment

Launch locally:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 and select a company universe, ticker and financing assumptions.

To regenerate the eligibility datasets from the project root:

```bash
python -m src.validate_universe
```

For Streamlit Community Cloud, configure the GitHub repository, branch `main`, entry point `app.py` and a compatible Python 3.13 environment. Verify dependency installation, model loading, financial results and application controls after deployment. Cloud deployment has not yet been verified.

## 13. Research Limitations

- Historical data is not live market data.
- Only 312 of 1,273 datasets satisfy the current input requirements.
- The models use different feature sets, limiting architectural comparisons.
- LSTM valuation coverage remains low under the tested assumptions.
- Lower forecasting MAE does not establish more accurate investment returns.
- Expanded valuation coverage is not an independent out-of-sample accuracy test.
- Financing, taxation, cash sweeps and exit assumptions are simplified.
- Additional eligible companies are not necessarily suitable LBO targets; screening metrics and historical metric definitions may differ across groups.
- Credit ratios are diagnostic indicators, not credit ratings or lender covenant tests.
- Scenario shocks are illustrative and do not have assigned probabilities.
- Cloud compatibility and exhaustive interactive testing remain outstanding.

## 14. Future Improvements

- Improve LSTM cash flow forecasting and introduce economically constrained forecasts.
- Investigate alternative architectures and comparable feature sets.
- Expand historical data coverage and assess missing-data limitations.
- Perform additional out-of-sample validation and compare projected valuations with actual outcomes.
- Introduce more detailed financing structures and credit assumptions.
- Investigate the causes of low LSTM valuation coverage.

## 15. Disclaimer

This project is intended for research and educational purposes. Model-generated forecasts and hypothetical investment returns do not guarantee actual financial performance and are not investment recommendations.
