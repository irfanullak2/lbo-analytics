# LSTM-Based Financial Forecasting and LBO Valuation

## 1. Project Overview

This project develops a machine learning-based financial
forecasting and Leveraged Buyout (LBO) valuation framework.

Long Short-Term Memory (LSTM) serves as the primary
forecasting model, while Ridge Regression serves as
a linear benchmark.

An interactive Streamlit dashboard allows users to
evaluate hypothetical acquisitions, modify financing
assumptions and compare model performance.

## 2. Research Objective

The objective is to investigate the application of
LSTM networks in financial forecasting and LBO valuation,
and compare their performance against a traditional
linear forecasting approach.

## 3. Dataset

The framework evaluates 132 screened LBO candidates
using historical quarterly financial information.

Financial variables include:

- Revenue
- EBITDA
- Capital Expenditure (CapEx)
- Net Working Capital (NWC)
- Depreciation and Amortization (D&A)

The LSTM also incorporates macroeconomic features.

## 4. Model Architecture

### Primary Model: LSTM

The LSTM model captures temporal relationships in
historical financial and macroeconomic data to generate
two-year operating forecasts.

### Benchmark Model: Ridge Regression

Ridge Regression provides a regularized linear
forecasting benchmark using historical financial features.

Both models feed their operating forecasts into a
shared LBO valuation engine.

## 5. Financial Engine

The differentiable LBO engine calculates:

- Acquisition enterprise value
- Initial debt and equity
- Interest expense
- Tax expense
- Free cash flow
- Mandatory debt repayments
- Optional debt repayments
- Accumulated cash
- Exit enterprise value
- Exit equity value
- Internal Rate of Return (IRR)
- Multiple on Invested Capital (MOIC)

The engine identifies operating cash shortfalls and
missed mandatory debt repayments.

Valuations are withheld when forecasts fail basic
economic plausibility or financial feasibility checks.

## 6. Interactive Dashboard

The Streamlit dashboard consists of three main columns.

### Company Overview

- Historical financial metrics
- LBO suitability score
- Historical financial trends
- Data coverage

### LSTM Financial Analysis

- Two-year operating forecasts
- Projected IRR and MOIC
- Projected EBITDA margins
- Exit valuation
- Equity investment growth
- Debt repayment
- Financial feasibility diagnostics

### Model Comparison

- Linear versus LSTM valuation results
- Revenue forecast comparison
- EBITDA forecast comparison
- Historical validation performance
- Valuation coverage comparison
- Research limitations

Users can modify the acquisition entry multiple
and initial debt multiple through the sidebar.

## 7. Historical Validation Results

Mean Absolute Error (MAE), where lower is better:

| Metric | Ridge | LSTM |
|---|---:|---:|
| Revenue | 2614.61 | 1739.48 |
| EBITDA | 780.70 | 610.08 |
| CapEx | 223.77 | 482.99 |
| NWC Ratio | 0.0722 | 0.1011 |
| D&A | 84.86 | 364.43 |

The historical validation results are based on
293 validation samples.

LSTM achieves lower validation errors in Revenue
and EBITDA forecasting.

Ridge achieves lower validation errors in CapEx,
NWC Ratio and D&A forecasting.

## 8. Valuation Coverage

Both models were evaluated across 132 screened
companies using the following assumptions:

- Entry EV / EBITDA multiple: 10x
- Debt / EBITDA multiple: 3x
- Exit EV / EBITDA multiple: 10x
- Holding period: 2 years

| Metric | Ridge | LSTM |
|---|---:|---:|
| Companies evaluated | 132 | 132 |
| Valid valuations | 129 | 30 |
| Forecast rejected | 1 | 6 |
| Financial distress | 2 | 96 |
| Valuation coverage | 97.73% | 22.73% |

Valuation coverage measures the proportion of
scenarios passing the implemented financial checks.

It does not establish forecasting or valuation accuracy.

## 9. Demonstration Scenario

The dashboard uses VEEV as its default demonstration
company, with a 10x entry multiple and 3x debt multiple.

| Metric | Ridge | LSTM |
|---|---:|---:|
| Projected IRR | 30.42% | 3.86% |
| Projected MOIC | 1.70x | 1.08x |

Both models pass the basic financial checks in
this hypothetical acquisition scenario.

## 10. Project Structure

```text
LBO-main/
├── Data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── best_lbo_forecaster.pt
│   ├── ridge_financial_model.joblib
│   └── ridge_lbo_model.joblib
├── src/
│   ├── data_loader.py
│   ├── lstm_model.py
│   ├── lbo_engine.py
│   ├── lbo_engine_original.py
│   ├── predictor.py
│   ├── train_ridge.py
│   ├── train_ridge_financial.py
│   └── lbo_financial_modeling.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Installation

Development environment:

- Python 3.13.7
- PyTorch 2.15.0 CPU
- Streamlit 1.68.0
- Pandas 3.1.2
- NumPy 2.5.5
- Scikit-learn 1.9.1

Open a terminal in the project directory.

Create a virtual environment:

```cmd
python -m venv .venv
```

Activate the virtual environment on Windows:

```cmd
.venv\Scripts\activate
```

Install the required dependencies:

```cmd
python -m pip install -r requirements.txt
```

The project requires the supplied historical data
and trained model files.

## 12. Running the Application

Launch the Streamlit dashboard:

```cmd
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

Select a company and adjust the financing assumptions
to explore the projected acquisition results.

## 13. Research Limitations

- Forecasts depend on historical data rather than
  live market information.

- The LSTM and Ridge models use different input
  feature sets, limiting direct architectural comparisons.

- LSTM demonstrates limited valuation coverage under
  the tested financing assumptions.

- Lower forecasting errors do not necessarily imply
  more accurate investment return predictions.

- Financial distress refers to the hypothetical
  acquisition, not the actual financial condition
  of the company.

- The financial engine uses simplified taxation,
  financing and exit assumptions.

- The causes of low LSTM valuation coverage require
  further investigation.

- Clean-environment installation remains to be verified.

## 14. Future Improvements

- Improve LSTM cash flow forecasting.
- Introduce economically constrained forecasts.
- Investigate alternative model architectures.
- Expand historical data coverage.
- Perform additional out-of-sample validation.
- Introduce more detailed financing scenarios.
- Evaluate projected valuations against actual outcomes.

## 15. Disclaimer

This project is intended for academic research and
educational purposes. Model-generated forecasts and
hypothetical investment returns do not guarantee
actual financial performance.