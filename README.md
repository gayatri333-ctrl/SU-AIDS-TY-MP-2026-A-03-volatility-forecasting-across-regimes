# MP-10.2 | Volatility Forecasting Across Regimes

### Regime-Conditioned Evaluation of Statistical and Machine Learning Models for Realised Volatility Forecasting

**Project Domain:** Time Series | Machine Learning | Deep Learning | Financial Data Science

---

## 1. Problem Statement

Financial markets experience different levels of volatility depending on market conditions. During calm periods, stock prices generally fluctuate within a relatively stable range, whereas turbulent periods involve larger and more unpredictable price movements.

Traditional statistical models such as GARCH and HAR-RV are widely used for volatility forecasting. However, Machine Learning and Deep Learning approaches may capture additional nonlinear patterns in financial time series.

The objective of this project is to develop and evaluate statistical, Machine Learning and Deep Learning models for forecasting realised volatility in the Indian stock market.

The project investigates whether Machine Learning models outperform traditional statistical approaches on unseen data and whether their forecasting performance changes across calm and turbulent market regimes.

It also examines whether implied volatility information from India VIX provides additional forecasting value beyond historical volatility models.

## 2. What Are We Going to Build?

We aim to develop a regime-aware financial volatility forecasting system using historical Indian stock market data.

The system will:

1. Collect historical NIFTY 50 and BANKNIFTY market data.
2. Collect historical India VIX data as an implied-volatility signal.
3. Calculate realised volatility using intraday market observations wherever available.
4. Identify calm and turbulent market regimes.
5. Develop statistical forecasting models using GARCH and HAR-RV.
6. Develop Machine Learning and Deep Learning models using LightGBM and LSTM.
7. Compare forecasting performance across different market regimes.
8. Investigate whether India VIX improves historical volatility forecasts.
9. Apply Diebold-Mariano statistical tests to evaluate whether differences in forecasting accuracy are significant.
10. Present the findings through an interactive forecasting dashboard.

## 3. Research Objectives

- Evaluate traditional statistical models against Machine Learning and Deep Learning approaches.
- Investigate the forecasting performance of different models during calm and turbulent market conditions.
- Examine the predictive contribution of implied volatility using India VIX.
- Determine whether complex ML models provide meaningful improvements over the HAR-RV baseline.
- Perform rigorous out-of-sample evaluation to avoid misleading forecasting results.
- Establish statistically defensible conclusions using Diebold-Mariano tests.

## 4. Research Gaps and Proposed Contributions

Existing research has explored statistical, Machine Learning and Deep Learning approaches for financial volatility forecasting. However, there is scope to investigate their comparative performance under different market conditions and across Indian market indices.

| Existing Research Approaches | Proposed Project Contributions |
|---|---|
| Focus on overall forecasting accuracy | Separate evaluation of calm and turbulent regimes |
| Heavy use of traditional statistical models | Comparison of GARCH, HAR-RV, LightGBM and LSTM |
| Limited focus on Indian market-specific evaluation in some studies | Primary evaluation using NIFTY 50 and secondary validation using BANKNIFTY |
| Historical volatility-based forecasting | Additional evaluation using India VIX |
| Comparison using error metrics | Statistical significance testing using Diebold-Mariano |
| Aggregate model evaluation | Investigation of model performance during turbulent market conditions |

**Proposed Research Contributions:**

1. Regime-conditioned volatility forecasting for Indian equity indices.
2. Comparative evaluation of statistical, ML and DL forecasting approaches.
3. Integration and evaluation of India VIX as an implied-volatility signal.
4. Statistical validation of forecasting performance differences.
5. Analysis of whether complex models provide meaningful improvements over strong statistical baselines.

*Note: These are proposed research directions. Their novelty will be verified through a systematic literature review.*

## 5. Datasets

The project will primarily use Indian financial market datasets.

| Dataset | Data Required | Purpose |
|---|---|---|
| NIFTY 50 | Historical OHLC and volume | Primary forecasting market |
| BANKNIFTY | Historical OHLC and volume | Secondary market validation |
| India VIX | Historical index values | Implied-volatility signal |
| Intraday Market Data | Intraday price observations | Realised volatility estimation |
| Oxford-Man Realized Library | Historical realised volatility measures | International market comparison |

### Dataset Sources

- **NIFTY 50 and BANKNIFTY:** [Nifty Indices](https://www.niftyindices.com/reports/historical-data)
- **India VIX:** [NSE India](https://www.nseindia.com/)
- **Historical Market Data:** [Yahoo Finance](https://finance.yahoo.com/)
- **Oxford-Man Realized Library:** [Oxford-Man Institute](https://realized.oxford-man.ox.ac.uk/)

### Realised Volatility Calculation

Realised variance will be estimated using intraday returns wherever suitable intraday data is available.

\[
RV_t = \sum_{i=1}^{n}r_{t,i}^{2}
\]

Where:

- \(RV_t\) = Realised variance for day \(t\).
- \(r_{t,i}\) = Intraday return.
- \(n\) = Number of intraday observations.

When intraday observations are unavailable, suitable daily volatility proxies may be investigated and clearly distinguished from true realised volatility.

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Collection | yfinance, NSE data sources |
| Data Processing | Pandas, NumPy |
| Statistical Modelling | ARCH, Statsmodels |
| Machine Learning | LightGBM, Scikit-learn |
| Deep Learning | PyTorch |
| Statistical Testing | SciPy, Statsmodels |
| Data Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 7. Forecasting Models

### Statistical Models

**1. GARCH (Generalized Autoregressive Conditional Heteroskedasticity)**

Models changing market volatility using historical information and conditional variance.

**2. HAR-RV (Heterogeneous Autoregressive Realised Volatility)**

Uses daily, weekly and monthly realised volatility components to forecast future volatility.

HAR-RV will serve as an important baseline model.

### Machine Learning Model

**3. LightGBM**

A gradient-boosting algorithm used to capture nonlinear relationships between historical volatility features, market indicators and future realised volatility.

### Deep Learning Model

**4. LSTM (Long Short-Term Memory)**

A recurrent neural network designed to learn temporal dependencies and sequential patterns in financial time series.

### Implied Volatility Experiment

India VIX will be incorporated into additional model specifications to investigate whether implied volatility provides useful information beyond historical volatility.

## 8. System Architecture

```text
             MARKET DATA COLLECTION
                       |
        +--------------+--------------+
        |              |              |
      NIFTY 50      BANKNIFTY      India VIX
        |              |              |
        +--------------+--------------+
                       |
              DATA PREPROCESSING
                       |
             FEATURE ENGINEERING
                       |
          REALISED VOLATILITY ESTIMATION
                       |
              REGIME IDENTIFICATION
                       |
              +--------+--------+
              |                 |
          CALM REGIME      TURBULENT REGIME
              |                 |
              +--------+--------+
                       |
              FORECASTING MODELS
                       |
        +--------------+--------------+
        |              |              |
      GARCH          HAR-RV        LightGBM
                                       |
                                     LSTM
        |              |              |
        +--------------+--------------+
                       |
               MODEL EVALUATION
                       |
          +------------+------------+
          |            |            |
         MAE          RMSE       DM TEST
          |            |            |
          +------------+------------+
                       |
             COMPARATIVE ANALYSIS
                       |
             STREAMLIT DASHBOARD
                       |
                FINAL FINDINGS
```

## 9. Model Evaluation Metrics

The following metrics will be used to evaluate forecasting performance:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute forecasting error |
| RMSE | Penalises larger forecasting errors |
| Diebold-Mariano Test | Tests whether forecast accuracy differences are statistically significant |

Model performance will be reported separately for:

- Overall market conditions.
- Calm market regimes.
- Turbulent market regimes.

## 10. Expected Outcomes

The expected project outcomes include:

- A comparative study of statistical, ML and DL volatility forecasting models.
- Identification of model strengths and weaknesses across different market regimes.
- Evaluation of the additional forecasting value of India VIX.
- Statistical evidence regarding forecasting performance differences.
- Actual versus predicted volatility visualizations.
- An interactive dashboard for exploring volatility forecasts and market regimes.
- A research report documenting methodology, experiments and findings.

The project does not assume that Machine Learning or Deep Learning will outperform traditional models. HAR-RV is a strong baseline, and small or absent improvements will also be treated as valid research findings.

## 11. Development Roadmap

| Phase | Development Activity |
|---|---|
| Phase 1 | Literature review and dataset collection |
| Phase 2 | Data cleaning and preprocessing |
| Phase 3 | Realised volatility estimation |
| Phase 4 | GARCH and HAR-RV implementation |
| Phase 5 | LightGBM implementation |
| Phase 6 | LSTM implementation |
| Phase 7 | Market regime identification |
| Phase 8 | India VIX integration |
| Phase 9 | Out-of-sample evaluation and DM testing |
| Phase 10 | Dashboard development and research documentation |

## 12. Hardware Requirements

- Laptop with 8 GB RAM or higher recommended.
- Python 3.x environment.
- Internet connection for data collection.
- GPU optional for LSTM training.
- Google Colab can be used for additional computational resources.

## 13. Project Structure

```text
MP-10.2-Volatility-Forecasting/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_realised_volatility.ipynb
│   ├── 04_regime_identification.ipynb
│   ├── 05_garch_model.ipynb
│   ├── 06_har_rv_model.ipynb
│   ├── 07_lightgbm_model.ipynb
│   ├── 08_lstm_model.ipynb
│   └── 09_model_evaluation.ipynb
│
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── visualization/
│
├── dashboard/
│   └── app.py
│
├── results/
│   ├── figures/
│   └── reports/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 14. Installation and Setup

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd MP-10.2-Volatility-Forecasting
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard after implementation:

```bash
streamlit run dashboard/app.py
```

## 15. Research Integrity and Validation

To ensure reliable scientific results:

- Use chronological training, validation and testing splits.
- Avoid random shuffling of time-series observations.
- Prevent look-ahead bias and data leakage.
- Ensure India VIX observations are aligned with the forecasting date.
- Use consistent forecasting horizons across comparable models.
- Perform model evaluation on unseen data.
- Report both improvements and cases where models do not outperform the baseline.

---

## 16. Project Information

**Project ID:** MP-10.2

**Project Title:** Volatility Forecasting Across Regimes

**Research Focus:** Regime-Conditioned Evaluation of Statistical and Machine Learning Models for Realised Volatility Forecasting

**Primary Market:** Indian Equity Market

**Primary Index:** NIFTY 50

**Secondary Index:** BANKNIFTY

**Research Areas:** Financial Time Series, Statistical Modelling, Machine Learning, Deep Learning and Volatility Forecasting.

---
Conclusion

This project aims to develop a systematic comparison of statistical and machine learning models for forecasting financial market volatility.

By considering different market regimes and incorporating India VIX, the project will investigate whether forecasting performance changes with market conditions and whether implied-volatility information improves prediction accuracy.

The primary focus will be on the NIFTY 50 index and the Indian financial market.

*This project is intended for academic research and financial forecasting evaluation. Its outputs are not investment recommendations.*
