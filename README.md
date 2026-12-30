<h1 align="center">MP-10.2 | Volatility Forecasting Across Regimes</h1>

<p align="center"><b>Regime-Conditioned Evaluation of Statistical and Machine Learning Models for Realised Volatility Forecasting</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/ML-LightGBM-green" alt="LightGBM">
  <img src="https://img.shields.io/badge/DL-LSTM-orange" alt="LSTM">
  <img src="https://img.shields.io/badge/Domain-Financial%20Forecasting-purple" alt="Financial Forecasting">
  <img src="https://img.shields.io/badge/Status-Research%20in%20Progress-yellow" alt="Research in Progress">
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="MIT License">
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#4-how-the-system-works">How It Works</a> •
  <a href="#5-forecasting-models">Models</a> •
  <a href="#9-model-evaluation">Evaluation</a> •
  <a href="#11-installation-and-setup">Setup</a> •
  <a href="#15-development-roadmap">Roadmap</a> •
  <a href="#20-license">License</a>
</p>

---

## Overview

Financial markets are unpredictable, but volatility exhibits measurable patterns that can be studied and forecasted.

Traditional statistical models such as GARCH and HAR-RV are widely used to forecast volatility, but their performance may change significantly with market conditions. Machine Learning and Deep Learning offer ways to capture nonlinear patterns in financial time series.

**MP-10.2 investigates whether modern ML and DL models can improve realised volatility forecasting over established statistical benchmarks, particularly during calm and turbulent market regimes.**

The research focuses on NIFTY 50 and BANKNIFTY, with India VIX as an implied-volatility signal. The objective is not simply lower prediction errors, but to establish whether improvements are statistically significant and consistent across market conditions.

## Project at a Glance

| Component          | Description                            |
| ------------------ | -------------------------------------- |
| Project ID         | MP-10.2                                |
| Research Domain    | Financial Time Series Forecasting      |
| Primary Market     | NIFTY 50                               |
| Secondary Market   | BANKNIFTY                              |
| Volatility Signal  | India VIX                              |
| Statistical Models | GARCH, HAR-RV                          |
| ML Model           | LightGBM                               |
| DL Model           | LSTM                                   |
| Evaluation         | MAE, RMSE, Diebold-Mariano Test        |
| Market Regimes     | Calm and Turbulent                     |
| Final Deliverable  | Research Study + Interactive Dashboard |

## 1. Problem Statement

Volatility plays a significant role in risk management, portfolio allocation, derivatives pricing and financial decision-making. Forecasting it accurately remains challenging, particularly during sudden market movements and financial stress.

Aggregate performance metrics can hide an important weakness: a model may perform well in stable markets but fail during turbulent periods.

This project develops a regime-conditioned forecasting framework that:

- Forecasts future realised volatility.
- Compares statistical, ML and DL models.
- Evaluates performance separately in calm and turbulent regimes.
- Investigates the additional information provided by implied volatility.
- Tests whether performance differences are statistically significant.

**Central Research Question**

> Can ML and DL models outperform classical volatility forecasting methods in Indian financial markets, and does their relative performance change across calm and turbulent regimes?

## 2. Research Objectives

1. Develop a reliable realised volatility estimation pipeline using Indian market data.
2. Establish GARCH and HAR-RV as statistical benchmarks.
3. Implement LightGBM and LSTM for volatility forecasting.
4. Identify calm and turbulent market regimes.
5. Compare forecasting accuracy separately across regimes.
6. Investigate whether India VIX provides incremental information.
7. Validate model differences using Diebold-Mariano tests.

## 3. Proposed Research Contributions

- **Regime-conditioned forecasting:** evaluate how forecasting errors change between calm and turbulent periods, not only overall accuracy.
- **Indian market evaluation:** NIFTY 50 as the primary study, BANKNIFTY as secondary validation.
- **Implied volatility integration:** test whether India VIX improves historical volatility models.
- **Statistical significance testing:** a smaller RMSE alone does not make a model better, so we apply the Diebold-Mariano test.

**Research positioning:** These are proposed contributions, not claims of entirely unexplored research. A systematic literature review will identify the exact novelty of the final study.

## 4. How the System Works

```mermaid
flowchart TD
    A["📈 NIFTY 50"] --> D
    B["🏦 BANKNIFTY"] --> D
    C["⚡ India VIX"] --> D
    D["🧹 Data Preprocessing"] --> E["🔢 Returns and Features"]
    E --> F["📊 Realised Volatility"]
    F --> G["🧭 Regime Labels<br/>(training-only threshold)"]
    G --> M

    subgraph M["🤖 Forecasting Models"]
        direction LR
        M1["GARCH"] ~~~ M2["HAR-RV"] ~~~ M3["LightGBM"] ~~~ M4["LSTM"]
    end

    M --> H["🌤️ Calm Regime Evaluation"]
    M --> I["🌪️ Turbulent Regime Evaluation"]
    H --> J["📏 MAE • RMSE • DM Test"]
    I --> J
    J --> K["🔍 India VIX Contribution"]
    K --> L["✅ Research Results"]
    L --> N["🖥️ Interactive Dashboard"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#111
    classDef process fill:#f3f4f6,stroke:#4b5563,color:#111
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef result fill:#dcfce7,stroke:#16a34a,color:#111

    class A,B,C data
    class D,E,F,G,H,I,J,K process
    class M1,M2,M3,M4 model
    class L,N result
```

## 5. Forecasting Models

| Model    | Category         | Purpose                                                           |
| -------- | ---------------- | ----------------------------------------------------------------- |
| GARCH    | Statistical      | Captures volatility clustering and conditional heteroskedasticity |
| HAR-RV   | Statistical      | Captures daily, weekly and monthly volatility patterns            |
| LightGBM | Machine Learning | Learns nonlinear relationships in market features                 |
| LSTM     | Deep Learning    | Learns sequential dependencies in time series                     |

### 5.1 GARCH

Generalized Autoregressive Conditional Heteroskedasticity estimates conditional variance from past squared returns and past conditional variance. It is a classical statistical benchmark.

### 5.2 HAR-RV

Heterogeneous Autoregressive Realised Volatility uses daily, weekly and monthly volatility. It can be surprisingly difficult for more complex models to outperform.

### 5.3 LightGBM

Gradient-boosted decision trees that learn nonlinear relationships. Potential features: lagged and rolling volatility, returns and absolute returns, trading volume, India VIX and regime indicators.

### 5.4 LSTM

A recurrent neural network that learns sequential patterns from historical volatility and selected market features.

## 6. India VIX: Implied Volatility Analysis

India VIX represents the market's expected volatility over the next 30 calendar days, derived from NIFTY option prices.

| Experiment | Inputs                            |
| ---------- | --------------------------------- |
| A          | Historical volatility features    |
| B          | India VIX features                |
| C          | Historical volatility + India VIX |

The experiments investigate whether India VIX improves accuracy, adds information beyond HAR-RV and GARCH, changes in contribution across regimes, and helps during turbulent periods.

India VIX and realised volatility must be aligned carefully in forecasting horizons and units.

## 7. Datasets

### 7.1 Primary Datasets

| Dataset    | Purpose                                             | Source                                                             |
| ---------- | --------------------------------------------------- | ------------------------------------------------------------------ |
| NIFTY 50   | Primary market: OHLC, returns, volatility           | [NIFTY Indices](https://www.niftyindices.com/reports/historical-data) |
| BANKNIFTY  | Secondary validation and cross-market comparison    | [NIFTY Indices](https://www.niftyindices.com/reports/historical-data) |
| India VIX  | Implied volatility signal and extra features        | [NSE India](https://www.nseindia.com/)                             |

### 7.2 Additional Dataset

The [Oxford-Man Institute Realized Library](https://realized.oxford-man.ox.ac.uk/) may be used for international comparison and cross-market validation. Its availability has changed, so archived or officially permitted distributions will be checked before use.

### 7.3 Data Requirements

| Variable            | Description                                      |
| ------------------- | ------------------------------------------------ |
| Date                | Trading date                                     |
| Open                | Opening price                                    |
| High                | Highest price                                    |
| Low                 | Lowest price                                     |
| Close               | Closing price                                    |
| Volume              | Trading volume                                   |
| Returns             | Calculated market returns                        |
| Realised Volatility | Calculated from intraday returns where available |
| India VIX           | Implied volatility observation                   |

**Important:** True intraday realised volatility requires intraday prices. Daily OHLC data supports range-based estimators, but these must not be presented as equivalent to intraday realised variance.

Realised variance is the sum of squared intraday returns:

$$RV_t = \sum_i r_{t,i}^2$$

## 8. Market Regime Identification

| Regime    | Characteristics                     |
| --------- | ----------------------------------- |
| Calm      | Relatively low realised volatility  |
| Turbulent | Relatively high realised volatility |

The threshold (for example, a historical volatility percentile) will be set using training data only and fixed before out-of-sample evaluation to prevent information leakage.

We will study performance in calm and turbulent markets, changes in model rankings across regimes, and reactions to volatility spikes.

## 9. Model Evaluation

| Metric               | Purpose                                  |
| -------------------- | ---------------------------------------- |
| MAE                  | Average absolute forecasting error       |
| RMSE                 | Penalises larger errors                  |
| MSE                  | Measures squared prediction errors       |
| Diebold-Mariano Test | Tests differences in predictive accuracy |

### Diebold-Mariano Test

Using properly aligned out-of-sample forecasts, we compare:

- GARCH vs HAR-RV.
- HAR-RV vs LightGBM.
- HAR-RV vs LSTM.
- Models with and without India VIX.

### Evaluation Strategy

We use chronological splitting, not random splitting: training period, validation period, out-of-sample test period, then separate calm and turbulent evaluation.

## 10. Technology Stack and Requirements

The project uses Python for data processing, statistical modelling, machine learning, evaluation and visualisation. The tools below are grouped by their role in the research workflow.

### 10.1 Technology badges

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-2E8B57?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualisation-11557C?style=for-the-badge)](https://matplotlib.org/)

</div>

### 10.2 Core technology stack

| Category | Technology | Role in this project |
|---|---|---|
| Programming language | **Python 3.10+** | Main language for the complete forecasting workflow |
| Development environment | **Jupyter Notebook** | Experimentation, analysis and documenting model results |
| Development environment | **Google Colab** | Optional cloud notebook environment |
| Code editor | **Visual Studio Code** | Writing, organising and debugging Python code |
| Data handling | **Pandas** | Loading, cleaning, joining and processing time-series data |
| Numerical computing | **NumPy** | Return, variance and numerical calculations |
| Statistical modelling | **ARCH** (`arch`) | Fitting GARCH-family volatility models |
| Statistical modelling | **Statsmodels** | HAR-RV and supporting statistical time-series analysis |
| Machine learning | **LightGBM** | Gradient-boosted decision-tree forecasting |
| Deep learning | **PyTorch** | Building and training the LSTM model |
| Preprocessing and metrics | **Scikit-learn** | Scaling, preprocessing and evaluation utilities |
| Visualisation | **Matplotlib** | Time-series, forecast and model-comparison plots |
| Visualisation | **Seaborn** | Statistical plots and heatmaps |
| Scientific/statistical tools | **SciPy** | Statistical calculations and supporting tests |


## 11. Installation and Setup

**Prerequisites:** Python 3.10+, Git, Jupyter Notebook or VS Code, and internet access for data collection.

```bash
git clone <YOUR_REPOSITORY_URL>
cd volatility-forecasting-across-regimes

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS (create with python3)

pip install -r requirements.txt
jupyter notebook               # experiments
streamlit run dashboard/app.py # dashboard
```

## 12. Repository Structure

Proposed structure:

```text
volatility-forecasting-across-regimes/
├── data/
│   ├── raw/            (nifty50, banknifty, india_vix)
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_realised_volatility.ipynb
│   ├── 04_regime_identification.ipynb
│   ├── 05_garch_model.ipynb
│   ├── 06_har_rv_model.ipynb
│   ├── 07_lightgbm_model.ipynb
│   ├── 08_lstm_model.ipynb
│   └── 09_model_comparison.ipynb
├── src/
│   ├── data/
│   ├── features/
│   ├── models/         (garch.py, har_rv.py, lightgbm_model.py, lstm_model.py)
│   ├── evaluation/     (metrics.py, diebold_mariano.py)
│   └── regimes/        (regime_detection.py)
├── experiments/        (historical_only, historical_plus_vix)
├── results/            (metrics, plots, reports)
├── dashboard/
│   └── app.py
├── docs/               (research_paper, literature_review, architecture)
├── tests/
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 13. Research Gaps and Existing Approaches

Existing research has explored statistical models, HAR-RV, ML, deep learning and regime-switching. We investigate their combined performance in a structured Indian-market evaluation.

| Existing approaches                | Proposed research                   |
| ---------------------------------- | ----------------------------------- |
| Aggregate forecasting performance  | Regime-wise performance             |
| Traditional statistical benchmarks | Statistical, ML and DL comparison   |
| Historical volatility features     | Historical + implied volatility     |
| Single-market evaluation           | NIFTY 50 and BANKNIFTY              |
| Error-based comparison             | Statistical significance testing    |
| General forecasting results        | Market-condition-specific analysis  |

Final novelty will be established after reviewing related publications.

## 14. Expected Results and Visualisations

- Actual versus predicted realised volatility.
- Results for GARCH, HAR-RV, LightGBM and LSTM.
- Calm versus turbulent comparisons.
- Historical-only versus India VIX-enhanced experiments.
- Model-wise MAE and RMSE comparisons.
- Diebold-Mariano test results.

No model performance or improvement is assumed in advance.

### Proposed Dashboard

Market overview, historical volatility charts, regime visualisation, model comparison, India VIX contribution analysis and significance reports.

## 15. Development Roadmap

| Phase | Development activity                     | Status  |
| ----- | ---------------------------------------- | ------- |
| 1     | Literature review and problem definition | Planned |
| 2     | Dataset collection                       | Planned |
| 3     | Data cleaning and feature engineering    | Planned |
| 4     | Realised volatility estimation           | Planned |
| 5     | Regime identification                    | Planned |
| 6     | GARCH and HAR-RV implementation          | Planned |
| 7     | LightGBM and LSTM implementation         | Planned |
| 8     | India VIX experiments                    | Planned |
| 9     | Out-of-sample evaluation                 | Planned |
| 10    | Diebold-Mariano testing                  | Planned |
| 11    | Interactive dashboard                    | Planned |
| 12    | Research paper and documentation         | Planned |

## 16. Limitations and Research Integrity

- No random shuffling of chronological observations.
- No future information in feature engineering.
- No data leakage between training and testing.
- Consistent forecast horizons across model comparisons.
- Clear documentation of missing or unavailable intraday data.
- Proper treatment of overlapping forecast horizons.
- Significance testing, not only visual comparison.
- Transparent reporting of negative, neutral and positive results.

**A complex model is not automatically better. If HAR-RV performs as well as or better than LightGBM or LSTM, that result will be reported honestly.**

## 17. Future Scope

- Additional Indian stocks and sectoral indices.
- Advanced regime-switching models.
- Transformer-based forecasting.
- Real-time volatility monitoring.
- Options-implied volatility term structures.
- Cross-market volatility spillover analysis.
- Portfolio risk management applications.

## 18. References and Resources

1. [NIFTY Indices – Historical Data](https://www.niftyindices.com/reports/historical-data)
2. [National Stock Exchange of India](https://www.nseindia.com/)
3. [Oxford-Man Institute Realized Library](https://realized.oxford-man.ox.ac.uk/)
4. [ARCH Documentation](https://arch.readthedocs.io/)
5. [LightGBM Documentation](https://lightgbm.readthedocs.io/)
6. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
7. [Statsmodels Documentation](https://www.statsmodels.org/)
8. [SciPy Documentation](https://docs.scipy.org/)
9. [Diebold and Mariano (1995) – Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599)
10. [Corsi (2009) – HAR-RV](https://doi.org/10.1093/jjfinec/nbp001)

## 19. Team and Collaboration

This is a collaborative research and development project. Our workflow uses a shared GitHub repository, feature branches, pull requests, code reviews and reproducible, documented experiments.

## 20. License

This project is intended to be released under the MIT License. See the LICENSE file for details.

---

<p align="center"><b>Forecasting Volatility. Understanding Market Regimes. Evaluating Models Scientifically.</b></p>
<p align="center">MP-10.2 | Financial Time Series Research</p>
