# Jupyter Notebooks for Ethiopia Financial Inclusion Forecasting

This directory contains comprehensive analysis notebooks for the Ethiopia Financial Inclusion forecasting project.

## Notebooks

### Task 1: Data Exploration and Enrichment
**File:** `task1_data_enrichment.ipynb`

- Load and understand the unified dataset schema
- Explore observations, events, and impact links
- Analyze data quality and temporal coverage
- Document data enrichment opportunities
- Create data enrichment log

### Task 2: Exploratory Data Analysis
**File:** `task2_eda.ipynb`

- Dataset overview and summary statistics
- Account ownership trajectory analysis (2011-2024)
- Mobile money growth trends
- Gender and geographic gap analysis
- Infrastructure correlation analysis
- Event timeline visualization
- Key insights documentation

### Task 3: Event Impact Modeling
**File:** `task3_event_impact_modeling.ipynb`

- Load and join impact links with events
- Build event-indicator association matrix
- Model event effects over time
- Validate against historical data
- Create impact heatmaps
- Document methodology and assumptions

### Task 4: Forecasting Access and Usage
**File:** `task4_forecasting.ipynb`

- Define target variables (Access and Usage)
- Build baseline trend models
- Create event-augmented forecasts
- Generate scenarios (optimistic/base/pessimistic)
- Calculate confidence intervals
- Forecast visualizations for 2025-2027
- Interpret results

## Running the Notebooks

1. Ensure virtual environment is activated:
```bash
source venv/bin/activate
```

2. Install Jupyter if not already installed:
```bash
pip install jupyter
```

3. Launch Jupyter:
```bash
jupyter notebook
```

4. Run notebooks in order (Task 1 → Task 2 → Task 3 → Task 4)

## Dependencies

All required packages are listed in `requirements.txt` in the project root.

## Outputs

Notebooks generate:
- Visualizations in `reports/figures/`
- Processed data in `data/processed/`
- Analysis reports in `reports/`
