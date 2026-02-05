"""
Unit tests for Ethiopia Financial Inclusion forecasting system
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from event_impact import EventImpactModeler
from forecasting import FinancialInclusionForecaster


class TestDataLoader:
    """Test data loading functionality"""
    
    def test_load_unified_data(self):
        loader = DataLoader(data_dir="data/raw")
        df = loader.load_unified_data()
        assert not df.empty
        assert 'record_type' in df.columns
        assert 'indicator_code' in df.columns
    
    def test_get_observations(self):
        loader = DataLoader(data_dir="data/raw")
        df = loader.load_unified_data()
        obs = loader.get_observations(df)
        assert all(obs['record_type'] == 'observation')
    
    def test_get_events(self):
        loader = DataLoader(data_dir="data/raw")
        df = loader.load_unified_data()
        events = loader.get_events(df)
        assert all(events['record_type'] == 'event')


class TestPreprocessor:
    """Test data preprocessing"""
    
    def test_create_time_series(self):
        loader = DataLoader(data_dir="data/raw")
        df = loader.load_unified_data()
        obs = loader.get_observations(df)
        
        preprocessor = DataPreprocessor()
        ts = preprocessor.create_time_series(obs, 'ACC_OWNERSHIP')
        assert not ts.empty
        assert 'ACC_OWNERSHIP' in ts.columns
    
    def test_calculate_growth_rates(self):
        data = pd.DataFrame({
            'value': [10, 12, 15, 18]
        })
        preprocessor = DataPreprocessor()
        growth = preprocessor.calculate_growth_rates(data, 'value')
        assert len(growth) == 4
        assert not pd.isna(growth.iloc[1])  # First value is NaN


class TestEventImpactModeler:
    """Test event impact modeling"""
    
    def test_create_event_indicator_matrix(self):
        loader = DataLoader(data_dir="data/raw")
        df, impact_links, _ = loader.load_all()
        events = loader.get_events(df)
        
        modeler = EventImpactModeler()
        indicators = ['ACC_OWNERSHIP', 'ACC_MM_ACCOUNT']
        matrix = modeler.create_event_indicator_matrix(events, impact_links, indicators)
        
        assert not matrix.empty
        assert matrix.shape[1] == len(indicators)
    
    def test_estimate_event_impact(self):
        loader = DataLoader(data_dir="data/raw")
        df, impact_links, _ = loader.load_all()
        
        modeler = EventImpactModeler()
        # Test with first link
        if not impact_links.empty:
            event_id = impact_links.iloc[0]['parent_id']
            indicator = impact_links.iloc[0]['related_indicator']
            impact = modeler.estimate_event_impact(event_id, indicator, impact_links)
            
            assert 'has_impact' in impact
            assert 'magnitude' in impact
            assert 'lag_months' in impact


class TestForecaster:
    """Test forecasting functionality"""
    
    def test_prepare_time_features(self):
        forecaster = FinancialInclusionForecaster()
        dates = pd.Series(pd.date_range('2020-01-01', periods=5, freq='YS'))
        features = forecaster.prepare_time_features(dates)
        
        assert features.shape[0] == 5
        assert features.shape[1] == 1
    
    def test_fit_trend_model(self):
        forecaster = FinancialInclusionForecaster()
        dates = pd.Series(pd.date_range('2020-01-01', periods=5, freq='YS'))
        values = pd.Series([10, 12, 15, 18, 20])
        
        model_dict = forecaster.fit_trend_model(dates, values, model_type='linear')
        
        assert 'model' in model_dict
        assert 'type' in model_dict
        assert model_dict['type'] == 'linear'
        assert 'r2_score' in model_dict
    
    def test_forecast_baseline(self):
        forecaster = FinancialInclusionForecaster()
        dates = pd.Series(pd.date_range('2020-01-01', periods=5, freq='YS'))
        values = pd.Series([10, 12, 15, 18, 20])
        
        model_dict = forecaster.fit_trend_model(dates, values)
        future_dates = pd.Series(pd.date_range('2025-01-01', periods=3, freq='YS'))
        forecast = forecaster.forecast_baseline(model_dict, future_dates)
        
        assert len(forecast) == 3
        assert all(~np.isnan(forecast))


class TestIntegration:
    """Integration tests for complete pipeline"""
    
    def test_end_to_end_forecast(self):
        # Load data
        loader = DataLoader(data_dir="data/raw")
        df, impact_links, _ = loader.load_all()
        obs = loader.get_observations(df)
        events = loader.get_events(df)
        
        # Initialize models
        modeler = EventImpactModeler()
        forecaster = FinancialInclusionForecaster()
        
        # Generate forecast
        forecast = forecaster.forecast_indicator(
            obs, 'ACC_OWNERSHIP', [2025, 2026, 2027],
            events_df=events,
            impact_links=impact_links,
            event_impact_modeler=modeler,
            include_events=True
        )
        
        assert not forecast.empty
        assert len(forecast) == 3
        assert 'base_forecast' in forecast.columns
        assert 'lower_95ci' in forecast.columns
        assert 'upper_95ci' in forecast.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
