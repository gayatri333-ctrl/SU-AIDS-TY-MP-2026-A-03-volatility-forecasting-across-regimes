# MP-10.2 | Volatility Forecasting Across Regimes

### Regime-Conditioned Evaluation of Statistical and Machine Learning Models for Realised Volatility Forecasting

\<p align="center">   \<strong>Time Series Analysis · Machine Learning · Deep Learning · Financial Data Science\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?logo=python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/Machine%20Learning-LightGBM-green](https://img.shields.io/badge/Machine%20Learning-LightGBM-green)" />   \<img src="[https://img.shields.io/badge/Deep%20Learning-LSTM-orange](https://img.shields.io/badge/Deep%20Learning-LSTM-orange)" />   \<img src="[https://img.shields.io/badge/Domain-Financial%20Forecasting-purple](https://img.shields.io/badge/Domain-Financial%20Forecasting-purple)" />   \<img src="[https://img.shields.io/badge/Status-Research%20in%20Progress-yellow](https://img.shields.io/badge/Status-Research%20in%20Progress-yellow)" />   \<img src="[https://img.shields.io/badge/License-MIT-lightgrey](https://img.shields.io/badge/License-MIT-lightgrey)" /> \</p>

---

## Overview

Financial markets are unpredictable, but volatility exhibits measurable patterns that can be studied and forecasted.

Traditional statistical models such as GARCH and HAR-RV have been widely used to estimate and forecast financial volatility. However, their predictive performance may change significantly depending on market conditions.

Machine Learning and Deep Learning approaches offer alternative ways to capture nonlinear patterns and complex relationships in financial time series.

**MP-10.2 investigates whether modern Machine Learning and Deep Learning models can improve realised volatility forecasting over established statistical benchmarks, particularly during calm and turbulent market regimes.**

The research focuses on Indian financial markets, primarily NIFTY 50 and BANKNIFTY, while incorporating India VIX as an implied-volatility signal.

The objective is not simply to achieve lower prediction errors, but to establish whether improvements are statistically significant and consistent across different market conditions.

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

Volatility is one of the most important quantities in financial markets. It plays a significant role in risk management, portfolio allocation, derivatives pricing and financial decision-making.

However, forecasting volatility accurately remains challenging, particularly during sudden market movements and periods of financial stress.

Many forecasting studies evaluate models using aggregate performance metrics. Such evaluation can hide an important weakness: a model may perform well during stable market conditions but fail during turbulent periods.

This project addresses the problem by developing a regime-conditioned forecasting framework that:

- Forecasts future realised volatility.
- Compares statistical, Machine Learning and Deep Learning models.
- Separately evaluates performance during calm and turbulent regimes.
- Investigates the additional predictive information provided by implied volatility.
- Tests whether observed performance differences are statistically significant.

**Central Research Question**

Can Machine Learning and Deep Learning models outperform classical volatility forecasting methods in Indian financial markets, and does their relative performance change across calm and turbulent market regimes?

## 2. Research Objectives

The project has seven primary objectives.

1. Develop a reliable realised volatility estimation pipeline using Indian market data.
2. Establish GARCH and HAR-RV as statistical benchmarks.
3. Implement LightGBM and LSTM for volatility forecasting.
4. Identify calm and turbulent market regimes.
5. Compare forecasting accuracy separately across market regimes.
6. Investigate whether India VIX provides incremental forecasting information.
7. Validate model differences using Diebold-Mariano statistical tests.

## 3. Proposed Research Contributions

The project focuses on four research directions.

### 3.1 Regime-Conditioned Forecasting

Most importantly, the research evaluates forecasting performance separately under different market conditions.

Rather than relying exclusively on overall model accuracy, we investigate how forecasting errors change between calm and turbulent periods.

### 3.2 Indian Market Evaluation

The primary study focuses on NIFTY 50, with BANKNIFTY used as a secondary validation market.

This provides an opportunity to investigate volatility forecasting in two different segments of the Indian equity market.

### 3.3 Implied Volatility Integration

India VIX provides information about expected market volatility.

We investigate whether incorporating India VIX into historical volatility forecasting models improves predictive performance.

### 3.4 Statistical Significance Testing

A model producing a smaller RMSE does not automatically mean it is statistically better.

We use the Diebold-Mariano test to investigate whether forecasting accuracy differences are statistically significant.

**Research positioning:** These are proposed contributions, not claims of entirely unexplored research. A systematic literature review will be used to identify the exact novelty of the final study.

## 4. How the System Works

The proposed framework follows a structured financial forecasting pipeline.

```text
              INDIAN FINANCIAL MARKETS
                         |
          +--------------+--------------+
          |              |              |
       NIFTY 50       BANKNIFTY      INDIA VIX
          |              |              |
          +--------------+--------------+
                         |
                DATA PREPROCESSING
                         |
              RETURNS AND FEATURES
                         |
              REALISED VOLATILITY
                         |
               REGIME IDENTIFICATION
                         |
              +----------+----------+
              |                     |
          CALM REGIME          TURBULENT REGIME
              |                     |
              +----------+----------+
                         |
                 FORECASTING MODELS
                         |
          +--------------+--------------+
          |              |              |
        GARCH          HAR-RV        LIGHTGBM
          |              |              |
          +--------------+--------------+
                         |
                       LSTM
                         |
                MODEL EVALUATION
                         |
          +--------------+--------------+
          |              |              |
         MAE            RMSE          DM TEST
          |              |              |
          +--------------+--------------+
                         |
              INDIA VIX CONTRIBUTION
                         |
                FINAL RESEARCH RESULTS
                         |
                INTERACTIVE DASHBOARD
```

## 5. Forecasting Models

We implement four primary forecasting models.

| Model    | Category         | Purpose                                                           |
| -------- | ---------------- | ----------------------------------------------------------------- |
| GARCH    | Statistical      | Captures volatility clustering and conditional heteroskedasticity |
| HAR-RV   | Statistical      | Captures daily, weekly and monthly volatility patterns            |
| LightGBM | Machine Learning | Learns nonlinear relationships in market features                 |
| LSTM     | Deep Learning    | Learns sequential dependencies in financial time series           |

### 5.1 GARCH

Generalized Autoregressive Conditional Heteroskedasticity.

GARCH models estimate conditional variance using past squared returns and past conditional variance.

It serves as a classical statistical benchmark.

### 5.2 HAR-RV

Heterogeneous Autoregressive Realised Volatility.

HAR-RV uses realised volatility over multiple time horizons:

- Daily volatility
- Weekly volatility
- Monthly volatility

It is an important benchmark because it can be surprisingly difficult for more complex models to outperform.

### 5.3 LightGBM

Light Gradient Boosting Machine.

LightGBM uses gradient-boosted decision trees to learn nonlinear relationships between market indicators and future realised volatility.

Potential features include:

- Lagged realised volatility.
- Rolling volatility.
- Returns and absolute returns.
- Trading volume.
- India VIX.
- Market regime indicators.

### 5.4 LSTM

Long Short-Term Memory.

LSTM is a recurrent neural network designed to learn sequential patterns.

It will use historical volatility and other selected market features to forecast future volatility.

## 6. India VIX: Implied Volatility Analysis

India VIX represents the market's expected volatility over the next 30 calendar days, derived from NIFTY options prices.

We investigate whether this information improves historical volatility forecasting.

Three experimental configurations are proposed:

| Experiment   | Inputs                            |
| ------------ | --------------------------------- |
| Experiment A | Historical volatility features    |
| Experiment B | India VIX features                |
| Experiment C | Historical volatility + India VIX |

The experiments will investigate:

- Whether India VIX improves forecasting accuracy.
- Whether it provides additional information beyond HAR-RV and GARCH.
- Whether its contribution changes across market regimes.
- Whether its inclusion improves forecasting during turbulent periods.

India VIX and realised volatility must be aligned carefully with respect to forecasting horizons and units.

## 7. Datasets

The research primarily uses Indian financial market data.

### 7.1 Primary Datasets

**NIFTY 50 Historical Data**

Purpose:

- Primary forecasting market.
- Historical OHLC prices.
- Return and volatility calculation.

Source: [https://www.niftyindices.com/reports/historical-data](https://www.niftyindices.com/reports/historical-data)

**BANKNIFTY Historical Data**

Purpose:

- Secondary market validation.
- Banking-sector volatility analysis.
- Cross-market model comparison.

Source: [https://www.niftyindices.com/reports/historical-data](https://www.niftyindices.com/reports/historical-data)

**India VIX Historical Data**

Purpose:

- Implied volatility signal.
- Additional forecasting features.
- Historical versus implied volatility analysis.

Source: [https://www.nseindia.com/](https://www.nseindia.com/)

### 7.2 Additional Dataset

**Oxford-Man Institute Realized Library**

Purpose:

- International realised volatility comparison.
- Additional time-series experiments.
- Cross-market validation.

Source: [https://realized.oxford-man.ox.ac.uk/](https://realized.oxford-man.ox.ac.uk/)

The original library's availability has changed, so archived or officially permitted distributions will be checked before use.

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

**Important:** True intraday realised volatility requires intraday price observations. Daily OHLC data can support alternative range-based volatility estimators, but these must not be presented as equivalent to intraday realised variance.

Realised variance is calculated as:

RV(t) = Sum of squared intraday returns

RV(t) = Σ r(t,i)²

## 8. Market Regime Identification

A major part of the research is distinguishing between calm and turbulent market conditions.

We propose identifying regimes using a predefined historical volatility threshold.

| Regime    | Characteristics                     |
| --------- | ----------------------------------- |
| Calm      | Relatively low realised volatility  |
| Turbulent | Relatively high realised volatility |

The threshold will be determined using a training-only procedure, such as a historical volatility percentile.

The regime definition will be fixed before out-of-sample evaluation to prevent information leakage.

The project will investigate:

- Forecasting performance in calm markets.
- Forecasting performance in turbulent markets.
- Changes in model rankings across regimes.
- Whether models react differently to volatility spikes.

## 9. Model Evaluation

Forecasting accuracy will be measured using multiple metrics.

| Metric               | Purpose                                  |
| -------------------- | ---------------------------------------- |
| MAE                  | Average absolute forecasting error       |
| RMSE                 | Penalises larger forecasting errors      |
| MSE                  | Measures squared prediction errors       |
| Diebold-Mariano Test | Tests differences in predictive accuracy |

### Diebold-Mariano Test

The Diebold-Mariano test compares the predictive accuracy of two forecasting models.

It helps determine whether the observed difference in forecasting errors is statistically significant.

We will compare:

- GARCH vs HAR-RV.
- HAR-RV vs LightGBM.
- HAR-RV vs LSTM.
- Models with and without India VIX.

The comparisons will be performed using properly aligned out-of-sample forecasts.

### Evaluation Strategy

We will use chronological time-series splitting rather than random train-test splitting.

The evaluation will include:

1. Training period.
2. Validation period.
3. Out-of-sample testing period.
4. Separate calm and turbulent regime evaluation.

This ensures that future information does not leak into model training.

## 10. Technology Stack

| Technology             | Application                     |
| ---------------------- | ------------------------------- |
| Python                 | Main programming language       |
| Pandas                 | Data manipulation               |
| NumPy                  | Numerical calculations          |
| SciPy                  | Statistical computations        |
| ARCH                   | GARCH modelling                 |
| Statsmodels            | HAR-RV and statistical analysis |
| Scikit-learn           | Preprocessing and evaluation    |
| LightGBM               | Machine Learning                |
| PyTorch                | LSTM development                |
| Matplotlib             | Static visualisation            |
| Plotly                 | Interactive charts              |
| Streamlit              | Dashboard development           |
| Jupyter / Google Colab | Experimentation                 |
| Git & GitHub           | Version control                 |

## 11. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Jupyter Notebook or VS Code.
- Internet connection for dataset collection.

### Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd volatility-forecasting-across-regimes
```

### Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Start Jupyter Notebook

```bash
jupyter notebook
```

### Run the dashboard

```bash
streamlit run app.py
```

## 12. Repository Structure

The proposed repository structure is:

```text
volatility-forecasting-across-regimes/
│
├── data/
│   ├── raw/
│   │   ├── nifty50/
│   │   ├── banknifty/
│   │   └── india_vix/
│   │
│   ├── processed/
│   └── external/
│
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
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   │   ├── garch.py
│   │   ├── har_rv.py
│   │   ├── lightgbm_model.py
│   │   └── lstm_model.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── diebold_mariano.py
│   │
│   └── regimes/
│       └── regime_detection.py
│
├── experiments/
│   ├── historical_only/
│   └── historical_plus_vix/
│
├── results/
│   ├── metrics/
│   ├── plots/
│   └── reports/
│
├── dashboard/
│   └── app.py
│
├── docs/
│   ├── research_paper/
│   ├── literature_review/
│   └── architecture/
│
├── tests/
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 13. Research Gaps and Existing Approaches

Existing financial forecasting research has explored statistical volatility models, HAR-RV, machine learning, deep learning and regime-switching techniques.

Our research aims to investigate their combined performance in a structured Indian-market evaluation.

| Existing approaches                | Proposed research                   |
| ---------------------------------- | ----------------------------------- |
| Aggregate forecasting performance  | Regime-wise forecasting performance |
| Traditional statistical benchmarks | Statistical, ML and DL comparison   |
| Historical volatility features     | Historical + implied volatility     |
| Single-market evaluation           | NIFTY 50 and BANKNIFTY              |
| Error-based comparison             | Statistical significance testing    |
| General forecasting results        | Market-condition-specific analysis  |

The novelty of the final research will be established after reviewing related academic publications and identifying which combinations, datasets and evaluation designs remain insufficiently studied.

## 14. Expected Results and Visualisations

The final system is expected to provide the following research outputs:

- Actual versus predicted realised volatility.
- GARCH and HAR-RV forecasting results.
- LightGBM and LSTM forecasting results.
- Calm versus turbulent regime comparisons.
- Historical-only versus India VIX-enhanced experiments.
- Model-wise MAE and RMSE comparisons.
- Diebold-Mariano statistical test results.

No model performance or improvement is assumed in advance.

### Proposed Dashboard

The interactive dashboard will include:

1. Market overview.
2. Historical volatility charts.
3. Market regime visualisation.
4. Forecasting model comparison.
5. India VIX contribution analysis.
6. Statistical significance reports.

## 15. Development Roadmap

| Phase    | Development activity                     | Status  |
| -------- | ---------------------------------------- | ------- |
| Phase 1  | Literature review and problem definition | Planned |
| Phase 2  | Dataset collection                       | Planned |
| Phase 3  | Data cleaning and feature engineering    | Planned |
| Phase 4  | Realised volatility estimation           | Planned |
| Phase 5  | Calm and turbulent regime identification | Planned |
| Phase 6  | GARCH and HAR-RV implementation          | Planned |
| Phase 7  | LightGBM and LSTM implementation         | Planned |
| Phase 8  | India VIX experiments                    | Planned |
| Phase 9  | Out-of-sample model evaluation           | Planned |
| Phase 10 | Diebold-Mariano testing                  | Planned |
| Phase 11 | Interactive dashboard                    | Planned |
| Phase 12 | Research paper and documentation         | Planned |

## 16. Limitations and Research Integrity

We aim to maintain a scientifically reproducible research process.

The following principles will be followed:

- No random shuffling of chronological financial observations.
- No future information in feature engineering.
- No data leakage between training and testing.
- Consistent forecast horizons across model comparisons.
- Clear documentation of missing or unavailable intraday data.
- Proper treatment of overlapping forecast horizons.
- Statistical significance testing rather than relying only on visual comparisons.
- Transparent reporting of negative, neutral and positive results.

**A complex model is not automatically a better model. If HAR-RV performs as well as or better than LightGBM or LSTM, that result will be reported honestly.**

## 17. Future Scope

Potential future extensions include:

- Additional Indian stocks and sectoral indices.
- Advanced regime-switching models.
- Transformer-based time-series forecasting.
- Real-time volatility monitoring.
- Options-implied volatility term structures.
- Cross-market volatility spillover analysis.
- Portfolio risk management applications.

These extensions will be considered after the core experimental framework is completed.

## 18. References and Resources

1. [NIFTY Indices – Historical Data](https://www.niftyindices.com/reports/historical-data)
2. [National Stock Exchange of India](https://www.nseindia.com/)
3. [Oxford-Man Institute Realized Library](https://realized.oxford-man.ox.ac.uk/)
4. [ARCH Python Documentation](https://arch.readthedocs.io/)
5. [LightGBM Documentation](https://lightgbm.readthedocs.io/)
6. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
7. [Statsmodels Documentation](https://www.statsmodels.org/)
8. [SciPy Documentation](https://docs.scipy.org/)
9. [Diebold and Mariano (1995) – Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599)
10. [HAR-RV Research – Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001)

## 19. Team and Collaboration

This is a collaborative research and development project.

Our development workflow will follow:

- Shared GitHub repository.
- Feature branches for individual modules.
- Pull requests for code integration.
- Code reviews before merging.
- Reproducible experiments and documented results.

Each contribution will be maintained with Git version history.

## 20. License

This project is intended to be released under the MIT License.

See the LICENSE file for details.

---

\<p align="center">   \<strong>Forecasting Volatility. Understanding Market Regimes. Evaluating Models Scientifically.\</strong> \</p>

\<p align="center">   MP-10.2 | Financial Time Series Research \</p>
