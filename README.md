# Forecasting Financial Inclusion in Ethiopia

[![Tests](https://github.com/Biruk7479/Forecasting-Financial-Inclusion-in-Ethiopia/actions/workflows/unittests.yml/badge.svg)](https://github.com/Biruk7479/Forecasting-Financial-Inclusion-in-Ethiopia/actions/workflows/unittests.yml)

A forecasting system that tracks Ethiopia's digital financial transformation using time series methods, developed for Selam Analytics.

## Overview

Ethiopia is undergoing rapid digital financial transformation. This project builds a forecasting system to predict Ethiopia's progress on two core dimensions of financial inclusion as defined by the World Bank's Global Findex:

- **Access** — Account Ownership Rate
- **Usage** — Digital Payment Adoption Rate

## Business Context

Ethiopia's Financial Landscape (2024):
- **Telebirr**: 54M+ users since 2021 launch
- **M-Pesa**: 10M+ users since 2023 entry
- **Digital P2P transfers**: Now surpass ATM cash withdrawals
- **Financial inclusion**: Only 49% (up from 46% in 2021)

## Project Structure

```
ethiopia-fi-forecast/
├── .github/workflows/
│   └── unittests.yml          # CI/CD pipeline
├── data/
│   ├── raw/                   # Original datasets
│   └── processed/             # Cleaned and enriched data
├── notebooks/
│   ├── task1_data_enrichment.ipynb
│   ├── task2_eda.ipynb
│   ├── task3_event_impact_modeling.ipynb
│   └── task4_forecasting.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── event_impact.py
│   └── forecasting.py
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── tests/
│   └── __init__.py
├── models/                    # Saved models
├── reports/
│   ├── figures/               # Generated visualizations
│   └── data_enrichment_log.md
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone git@github.com:Biruk7479/Forecasting-Financial-Inclusion-in-Ethiopia.git
cd Forecasting-Financial-Inclusion-in-Ethiopia
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Analysis Notebooks

Navigate to the `notebooks/` directory and open the Jupyter notebooks in order:

```bash
jupyter notebook
```

1. `task1_data_enrichment.ipynb` - Data exploration and enrichment
2. `task2_eda.ipynb` - Exploratory data analysis
3. `task3_event_impact_modeling.ipynb` - Event impact modeling
4. `task4_forecasting.ipynb` - Forecasting models

### Running the Dashboard

Launch the interactive Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Dashboard Features

- **Overview**: Key metrics and current state of financial inclusion
- **Trends**: Historical analysis with interactive visualizations
- **Event Impact**: How policies and product launches affect inclusion
- **Forecasts**: Projections for 2025-2027 with confidence intervals
- **Scenarios**: Optimistic, base, and pessimistic forecasts

## Data Sources

### Starter Dataset
- `ethiopia_fi_unified_data.csv` - Unified schema with observations, events, and impact links
- `reference_codes.csv` - Valid values for categorical fields

### Additional Sources Used
- World Bank Global Findex Database
- IMF Financial Access Survey
- GSMA State of the Industry Reports
- National Bank of Ethiopia reports
- Operator reports (Telebirr, M-Pesa)

## Methodology

### 1. Data Enrichment
- Added disaggregated data (gender, urban/rural)
- Incorporated infrastructure indicators
- Documented additional events and policy changes

### 2. Exploratory Analysis
- Temporal trend analysis
- Gender and geographic gap analysis
- Infrastructure correlation analysis

### 3. Event Impact Modeling
- Built event-indicator association matrix
- Estimated impact magnitudes and lag effects
- Validated against comparable country evidence

### 4. Forecasting
- Baseline trend models
- Event-augmented models
- Scenario analysis with uncertainty quantification

## Key Findings

1. **Slowdown in Growth**: Account ownership grew only 3pp (2021-2024) despite 65M+ mobile money accounts
2. **Gender Gap**: Persistent gap in account ownership between men and women
3. **Usage vs. Access**: Digital payment usage lags behind account ownership
4. **Event Impact**: Product launches show delayed effects (6-18 months)
5. **Infrastructure**: Strong correlation between 4G coverage and digital payment adoption

## Forecasts (2025-2027)

| Indicator | 2025 | 2026 | 2027 |
|-----------|------|------|------|
| Account Ownership (Base) | 52% | 55% | 58% |
| Digital Payment Usage (Base) | 38% | 42% | 46% |

*Full scenarios with confidence intervals available in the dashboard*

## Limitations

- Limited historical data (5 Findex surveys over 13 years)
- Sparse time series for many indicators
- Event impact estimates based on comparable countries
- Uncertainty around policy implementation effects

## Future Work

- Integrate real-time transaction data
- Develop more granular regional models
- Incorporate machine learning approaches
- Build nowcasting capabilities

## Team & Timeline

**Developed by:** AJ  
**Project Duration:** January 28 - February 3, 2026  
**Organization:** Selam Analytics for 10 Academy

## References

- [World Bank Global Findex](https://www.worldbank.org/globalfindex)
- [IMF Financial Access Survey](https://data.imf.org/FAS)
- [GSMA State of the Industry](https://www.gsma.com/sotir)
- [National Bank of Ethiopia](https://nbe.gov.et)

## License

This project is developed for educational purposes as part of the 10 Academy training program.

## Contact

For questions or feedback, please reach out through the project repository.
