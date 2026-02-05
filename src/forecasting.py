"""
Forecasting utilities for financial inclusion indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


class FinancialInclusionForecaster:
    """Forecast financial inclusion indicators"""
    
    def __init__(self):
        self.models = {}
        self.scaler = None
        
    def prepare_time_features(self, dates: pd.Series) -> np.ndarray:
        """
        Convert dates to numeric features
        
        Args:
            dates: Series of dates
            
        Returns:
            Numeric array of years since start
        """
        base_year = dates.min().year
        years = dates.apply(lambda x: x.year + (x.month - 1) / 12.0 - base_year)
        return years.values.reshape(-1, 1)
    
    def fit_trend_model(self, dates: pd.Series, values: pd.Series,
                       model_type: str = 'linear') -> Dict:
        """
        Fit trend model to historical data
        
        Args:
            dates: Date series
            values: Value series
            model_type: 'linear' or 'polynomial'
            
        Returns:
            Dictionary with model and metadata
        """
        X = self.prepare_time_features(dates)
        y = values.values
        
        if model_type == 'polynomial':
            poly = PolynomialFeatures(degree=2)
            X_poly = poly.fit_transform(X)
            model = LinearRegression()
            model.fit(X_poly, y)
            
            return {
                'model': model,
                'poly_features': poly,
                'type': 'polynomial',
                'base_year': dates.min().year,
                'r2_score': model.score(X_poly, y)
            }
        else:
            model = LinearRegression()
            model.fit(X, y)
            
            return {
                'model': model,
                'poly_features': None,
                'type': 'linear',
                'base_year': dates.min().year,
                'r2_score': model.score(X, y)
            }
    
    def forecast_baseline(self, model_dict: Dict, future_dates: pd.Series) -> np.ndarray:
        """
        Generate baseline forecast
        
        Args:
            model_dict: Model dictionary from fit_trend_model
            future_dates: Dates to forecast
            
        Returns:
            Forecast values
        """
        X_future = self.prepare_time_features(future_dates)
        
        if model_dict['type'] == 'polynomial':
            X_future = model_dict['poly_features'].transform(X_future)
        
        predictions = model_dict['model'].predict(X_future)
        return predictions
    
    def calculate_confidence_interval(self, model_dict: Dict, 
                                     historical_dates: pd.Series,
                                     historical_values: pd.Series,
                                     future_dates: pd.Series,
                                     confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate confidence intervals for forecasts
        
        Args:
            model_dict: Model dictionary
            historical_dates: Historical dates
            historical_values: Historical values
            future_dates: Future dates
            confidence: Confidence level (0-1)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Calculate residual standard error
        X_hist = self.prepare_time_features(historical_dates)
        if model_dict['type'] == 'polynomial':
            X_hist = model_dict['poly_features'].transform(X_hist)
        
        predictions_hist = model_dict['model'].predict(X_hist)
        residuals = historical_values.values - predictions_hist
        residual_std = np.std(residuals)
        
        # Get baseline forecast
        forecast = self.forecast_baseline(model_dict, future_dates)
        
        # Calculate interval width (increases with time)
        n_future = len(future_dates)
        z_score = 1.96 if confidence == 0.95 else 2.576  # 95% or 99%
        
        interval_widths = [residual_std * z_score * (1 + i * 0.1) for i in range(n_future)]
        
        lower_bound = forecast - interval_widths
        upper_bound = forecast + interval_widths
        
        return lower_bound, upper_bound
    
    def forecast_with_events(self, baseline_forecast: np.ndarray,
                           events_df: pd.DataFrame,
                           impact_links: pd.DataFrame,
                           indicator_code: str,
                           forecast_dates: pd.Series,
                           event_impact_modeler) -> np.ndarray:
        """
        Adjust forecast based on expected events
        
        Args:
            baseline_forecast: Baseline forecast values
            events_df: Events DataFrame
            impact_links: Impact relationships
            indicator_code: Target indicator
            forecast_dates: Forecast dates
            event_impact_modeler: EventImpactModeler instance
            
        Returns:
            Adjusted forecast
        """
        adjusted = baseline_forecast.copy()
        
        # Find future events
        latest_hist = forecast_dates.min()
        future_events = events_df[events_df['event_date'] < forecast_dates.max()]
        
        for i, date in enumerate(forecast_dates):
            cumulative_impact = event_impact_modeler.calculate_cumulative_impact(
                future_events,
                impact_links,
                indicator_code,
                latest_hist,
                date
            )
            adjusted[i] += cumulative_impact
        
        return adjusted
    
    def create_scenarios(self, baseline: np.ndarray,
                        lower_ci: np.ndarray,
                        upper_ci: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Create optimistic, base, and pessimistic scenarios
        
        Args:
            baseline: Baseline forecast
            lower_ci: Lower confidence interval
            upper_ci: Upper confidence interval
            
        Returns:
            Dictionary with three scenarios
        """
        return {
            'optimistic': upper_ci,
            'base': baseline,
            'pessimistic': lower_ci
        }
    
    def forecast_indicator(self, historical_data: pd.DataFrame,
                          indicator_code: str,
                          forecast_years: List[int],
                          events_df: Optional[pd.DataFrame] = None,
                          impact_links: Optional[pd.DataFrame] = None,
                          event_impact_modeler = None,
                          include_events: bool = False) -> pd.DataFrame:
        """
        Complete forecasting pipeline for an indicator
        
        Args:
            historical_data: Historical observations
            indicator_code: Indicator to forecast
            forecast_years: Years to forecast
            events_df: Events DataFrame
            impact_links: Impact relationships
            event_impact_modeler: EventImpactModeler instance
            include_events: Whether to adjust for events
            
        Returns:
            DataFrame with forecasts and confidence intervals
        """
        # Filter historical data
        hist = historical_data[
            historical_data['indicator_code'] == indicator_code
        ].sort_values('observation_date')
        
        if hist.empty:
            return pd.DataFrame()
        
        # Fit model
        model_dict = self.fit_trend_model(
            hist['observation_date'],
            hist['value_numeric'],
            model_type='linear'
        )
        
        # Create future dates
        future_dates = pd.Series([
            pd.Timestamp(f'{year}-01-01') for year in forecast_years
        ])
        
        # Baseline forecast
        baseline = self.forecast_baseline(model_dict, future_dates)
        
        # Confidence intervals
        lower, upper = self.calculate_confidence_interval(
            model_dict,
            hist['observation_date'],
            hist['value_numeric'],
            future_dates
        )
        
        # Event adjustment
        if include_events and events_df is not None and impact_links is not None:
            baseline = self.forecast_with_events(
                baseline,
                events_df,
                impact_links,
                indicator_code,
                future_dates,
                event_impact_modeler
            )
        
        # Create scenarios
        scenarios = self.create_scenarios(baseline, lower, upper)
        
        # Compile results
        results = pd.DataFrame({
            'year': forecast_years,
            'date': future_dates,
            'base_forecast': baseline,
            'lower_95ci': lower,
            'upper_95ci': upper,
            'optimistic': scenarios['optimistic'],
            'pessimistic': scenarios['pessimistic'],
            'indicator_code': indicator_code,
            'model_type': model_dict['type'],
            'r2_score': model_dict['r2_score']
        })
        
        # Ensure values stay within reasonable bounds (0-100 for percentages)
        for col in ['base_forecast', 'lower_95ci', 'upper_95ci', 'optimistic', 'pessimistic']:
            results[col] = results[col].clip(0, 100)
        
        return results
    
    def forecast_multiple_indicators(self, historical_data: pd.DataFrame,
                                    indicator_codes: List[str],
                                    forecast_years: List[int],
                                    events_df: Optional[pd.DataFrame] = None,
                                    impact_links: Optional[pd.DataFrame] = None,
                                    event_impact_modeler = None,
                                    include_events: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Forecast multiple indicators
        
        Args:
            historical_data: Historical observations
            indicator_codes: List of indicators
            forecast_years: Years to forecast
            events_df: Events DataFrame
            impact_links: Impact relationships
            event_impact_modeler: EventImpactModeler instance
            include_events: Whether to adjust for events
            
        Returns:
            Dictionary mapping indicator codes to forecast DataFrames
        """
        forecasts = {}
        
        for code in indicator_codes:
            forecasts[code] = self.forecast_indicator(
                historical_data,
                code,
                forecast_years,
                events_df,
                impact_links,
                event_impact_modeler,
                include_events
            )
        
        return forecasts
