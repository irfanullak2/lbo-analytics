# LBO Analytics Dashboard

**Machine learning–assisted leveraged buyout analysis**

An interactive Streamlit research platform combining residual Long Short-Term Memory (LSTM) forecasting, residual Ridge Regression, a persistence benchmark and a shared differentiable LBO valuation engine.

## 1. Research objective

Investigate whether machine learning improves corporate financial forecasts and hypothetical leveraged buyout valuations relative to linear and naive forecasting benchmarks. The platform supports historical financial analysis, two-year operating forecasts, acquisition modeling, scenario analysis and credit diagnostics.

## 2. Data and company universe

| Category | Count |
|---|---:|
| Original company datasets | 1,273 |
| Corrected company datasets | 1,012 |
| Cleaned company datasets | 994 |
| Exported cleaned quarterly observations | 15,402 |
| Forecasting-eligible companies | 640 |
| Screened LBO candidates | 124 |
| Additional eligible companies | 516 |
| Rejected cleaned companies | 354 |
| Forecasting eligibility rate | 64.39% |

Corporate financial data originates from SimFin and university-provided datasets. Macroeconomic data originates from FRED. The financial pipeline corrects accounting inputs, flags reconciliation problems, filters invalid records and checks historical continuity. Original datasets are preserved separately.

The forecasting pipeline requires at least eight consecutive recent aligned quarters, finite inputs, positive LTM revenue and positive LTM EBITDA. Eligibility does not establish acquisition suitability. Historical endpoints differ across companies and the data is not live.

## 3. Forecasting methodology

Each forecasting sample contains eight quarterly observations and nine features:

| Financial features | Macroeconomic features |
|---|---|
| Revenue | Federal funds rate (FEDFUNDS) |
| EBITDA | Baa–Treasury spread (BAA10Y) |
| D&A | CPI (CPIAUCSL) |
| CapEx | Industrial production (INDPRO) |
| Change in net working capital | |

Financial amounts are expressed in USD millions. Positive change in working capital represents a cash outflow. Forecasts contain two annual observations for each of five financial variables: revenue, EBITDA, CapEx, change in working capital and D&A.

- **Persistence:** repeats the latest four-quarter financial totals for both forecast years.
- **Residual Ridge:** learns corrections to persistence using 73 input features (72 flattened historical features plus entry EBITDA). The final model uses alpha = 500, an SVD solver and float64 precision.
- **Residual LSTM V2:** learns corrections to persistence from sequential financial and macroeconomic inputs and entry EBITDA. The selected model has 57,354 trainable parameters; its best validation checkpoint was epoch 76.

The same financial engine is used for all three models. Final models and dataset splits were frozen before independent test evaluation, with SHA256 integrity checks.

## 4. Experimental design

| Split | Companies | Samples |
|---|---:|---:|
| Training | 299 | 1,174 |
| Validation | 64 | 236 |
| Independent test | 65 | 272 |
| Total | 428 | 1,682 |

There is zero company overlap between splits. This is a company-held-out experiment, not a time-held-out test. Multiple historical windows from the same company are not statistically independent. Model selection used validation data; the final test set was reserved for evaluation.

## 5. Independent forecasting results

Mean absolute error (MAE), in USD millions; lower is better. Results cover 272 test samples and two annual forecasts per sample.

| Variable | Persistence | Residual Ridge | Residual LSTM V2 |
|---|---:|---:|---:|
| Revenue | 1,858.95 | 1,780.25 | **1,611.73** |
| EBITDA | 364.60 | 338.61 | **309.37** |
| CapEx | **101.92** | 159.68 | 130.61 |
| Change in NWC | 378.74 | 320.79 | **303.13** |
| D&A | **31.44** | 46.84 | 49.57 |
| Standardized test loss | **3.713485** | 3.741455 | 3.798576 |

LSTM improves MAE relative to Ridge for revenue (9.47%), EBITDA (8.64%), CapEx (18.21%) and change in NWC (5.50%), but performs worse for D&A (5.82%). Persistence achieves the lowest aggregate standardized loss. All three models have negative test R² for change in NWC. No model dominates across all metrics.

## 6. Financial valuation engine

The shared PyTorch engine calculates entry enterprise value, debt and sponsor equity, interest, taxes, net income, free cash flow, mandatory principal repayments, optional cash sweeps, retained cash, exit enterprise value, exit equity, IRR and MOIC. Interest is solved iteratively using average beginning and ending debt balances.

| Default assumption | Value |
|---|---:|
| Entry EV / EBITDA | 10x |
| Initial debt / EBITDA | 3x |
| Exit EV / EBITDA | 10x |
| Holding period | 2 years |
| Corporate tax | 25% |
| Mandatory annual amortization | 5% of initial debt, limited by outstanding debt |

The modeled borrowing rate is the historical federal funds rate plus credit spread plus two percentage points, bounded between 4% and 15%. Financing assumptions can be adjusted through the dashboard. Forecasts failing plausibility checks or modeled funding requirements do not receive valid return estimates. Debt-service ratios with zero denominators are undefined.

## 7. Independent LBO evaluation

Actual subsequent financial statements are passed through the same hypothetical LBO engine to create reference valuations; these are not realized transaction returns. Of 272 reference scenarios, 173 are valid and 99 exhibit modeled distress. The common-valid subset contains 99 scenarios valid for all models and the reference.

| Model | IRR MAE (percentage points) | MOIC MAE |
|---|---:|---:|
| Persistence | 18.77 | 0.5100 |
| Residual Ridge | 18.22 | 0.4961 |
| Residual LSTM V2 | **16.78** | **0.4457** |

LSTM has the lowest return errors on the common-valid subset, not necessarily on other subsets. Its distress recall is 42.11% among comparable scenarios, versus 53.85% for Ridge and 68.69% for persistence. Rejected forecasts are excluded from comparable distress classification. These limitations matter for risk interpretation.

## 8. Valuation coverage

Recorded expanded-universe evaluation results, separate from independent forecasting accuracy:

| Universe | Persistence | Residual Ridge | Residual LSTM V2 |
|---|---:|---:|---:|
| Screened candidates (124) | 100 (80.65%) | 0 (0.00%) | 78 (62.90%) |
| All eligible (640) | 409 (63.91%) | 65 (10.16%) | 333 (52.03%) |
| Additional eligible (516) | 309 (59.88%) | 65 (12.60%) | 255 (49.42%) |

All 640 company evaluations completed without unexpected runtime errors in the recorded local evaluation. Coverage measures acceptance by implemented checks, not accuracy. Ridge rejected 506 forecasts in the expanded universe. Macroeconomic distribution shift is a documented limitation: historical macro substitution improved Ridge plausibility in a five-company diagnostic, but is not a validated production correction.

## 9. LBO screening and fit scores

Full screening requires 20 consecutive quarters, positive quarterly revenue, LTM EBITDA between USD 20M and USD 1,500M, and cash conversion of at least 60%. Cash conversion is the proxy (LTM EBITDA − LTM CapEx) / LTM EBITDA.

| Score component | Weight |
|---|---:|
| Cash conversion | 35% |
| EBITDA margin stability | 30% |
| Revenue CAGR | 20% |
| Average quarterly EBITDA margin | 15% |

Scores use weighted percentile comparisons. The dashboard retains the recalculated screening scores for the 124 screened candidates, provides benchmark scores for other companies with sufficient history, and preliminary scores for shorter consecutive histories. Preliminary scores are not directly comparable with full screening scores. A benchmark score does not imply that screening requirements are met. Uploaded companies are not inserted into the existing candidate ranking.

## 10. Custom company uploads

Users can download fictional CSV or Excel templates and upload their own quarterly financial history. Required columns:

| Column | Meaning |
|---|---|
| Period_End | Quarterly reporting date |
| Revenue | Quarterly revenue |
| EBITDA | Quarterly EBITDA |
| DA | Non-negative depreciation and amortization |
| CapEx | Non-negative capital expenditure |
| Delta_NWC | Change in net working capital; positive is a cash outflow |

Use standalone quarterly amounts in USD millions, not cumulative year-to-date figures. At least eight consecutive quarters and matching historical macroeconomic coverage are required. The application validates inputs and automatically supplies macroeconomic features. Uploads support forecasting, hypothetical valuation, scenarios, risk diagnostics and fit scoring without retraining. Private-company predictive accuracy has not been independently established. Do not upload confidential information to public deployments.

## 11. Dashboard modules

| Module | Functionality |
|---|---|
| Overview | Financial metrics, fit score, investment highlights and acquisition structure |
| Screening | Company universe, filters and candidate exports |
| Forecasts | Historical trends and two-year operating forecasts |
| LBO Model | Annual financial statements, debt schedule and funding diagnostics |
| Returns | Equity value creation waterfall and return sensitivity |
| Scenarios | Bull/base/bear stress tests and leverage sensitivity |
| Risk | DSCR, interest coverage, leverage and cash shortfalls |
| Model Comparison | Persistence, Ridge and LSTM forecasts and returns |
| Research | Independent test results, valuation errors, coverage and limitations |

Selected analysis tables can be downloaded as CSV files.

## 12. Demonstration

At 10x entry, 3x debt and 10x exit multiples, the fictional upload template produces LTM revenue of USD 590M, LTM EBITDA of USD 129M and a preliminary fit score of 70.8/100. Residual LSTM V2 produces a hypothetical IRR of 38.24% and MOIC of 1.91x; persistence produces 5.28% and 1.11x. Ridge valuation is withheld because its forecast contains negative CapEx. These are illustrative outputs, not investment recommendations.

## 13. Runtime project structure

```text
lbo-analytics/
├── .streamlit/config.toml
├── Data/
│   ├── raw/
│   │   ├── companies_clean/
│   │   └── macro/
│   └── processed/experiment/
│       ├── screened_lbo_candidates.csv
│       ├── categorized_universe.csv
│       ├── rejected_companies.csv
│       ├── final_test_metrics.csv
│       ├── final_test_loss.csv
│       ├── final_lbo_errors.csv
│       ├── final_lbo_coverage.csv
│       ├── final_lbo_distress.csv
│       └── universe_valuation_coverage.csv
├── models/experiment/final/
│   ├── lstm_residual_v2.pt
│   ├── ridge_residual_stable.joblib
│   └── model_hashes.csv
├── src/
│   ├── data_loader_experiment.py
│   ├── upload_data_loader.py
│   ├── predictor_experiment.py
│   ├── lstm_model_experiment.py
│   ├── lbo_engine.py
│   └── lbo_scoring.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

Additional research scripts, training tensors, audit files and earlier models are retained locally for reproducibility. The tree above describes runtime dependencies, not a claim that all files are publicly distributable.

## 14. Installation and deployment

Tested local environment: Windows, Python 3.13.7. Dependency versions are pinned in `requirements.txt`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

Open http://localhost:8501. The required licensed runtime data and trained models must be available in their expected locations. A source-only checkout is insufficient to run the full dashboard.

Planned public deployment: GitHub and Streamlit Community Cloud, entry point `app.py`, compatible Python 3.13 environment. Public deployment remains subject to data and model permissions, Linux dependency testing and upload security review. Local execution has been demonstrated; cloud execution has not yet been verified.

## 15. Data attribution and permissions

- [SimFin](https://www.simfin.com/) — historical corporate financial statements.
- [FRED](https://fred.stlouisfed.org/) — FEDFUNDS, BAA10Y, CPIAUCSL and INDPRO; underlying series providers may impose additional conditions.
- University-provided materials — applicable institutional and original-provider terms must be respected.

Data and model redistribution permissions must be documented before public release. The repository's source-code permissions do not automatically extend to third-party data or trained model artifacts. No endorsement by data providers is implied.

## 16. Research limitations and future work

- Historical observations are not live financial information; company histories can be stale.
- The independent experiment tests unseen companies, not unseen time periods; macroeconomic regime shifts may impair inference.
- Persistence outperforms both learned models on aggregate standardized test loss.
- Working capital forecasting and distress detection remain weak; forecast rejection and conditional valuation coverage introduce selection effects.
- The engine uses simplified financing, taxation, cash sweeps and exit assumptions. It does not establish actual transaction feasibility or realized returns.
- Fit scores are heuristic, reference-universe-dependent measures rather than calibrated probabilities of acquisition success.
- Scenario shocks are illustrative and do not have assigned probabilities. Credit diagnostics are not credit ratings or lender covenant tests.
- Future work includes time-held-out validation, economically constrained forecasts, sector-aware screening, improved working capital modeling and independent private-company evaluation.

## Disclaimer

This project is intended for academic research and educational purposes. Forecasts and hypothetical LBO returns do not guarantee actual financial performance and are not investment recommendations.
