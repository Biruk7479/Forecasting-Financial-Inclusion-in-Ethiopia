"""
Data preprocessing utilities
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional


class DataPreprocessor:
    """Preprocess and enrich Ethiopia FI data"""
    
    def __init__(self):
        pass
    
    def create_time_series(self, df: pd.DataFrame, indicator_code: str, 
                          date_col: str = 'observation_date') -> pd.DataFrame:
        """
        Create time series for an indicator
        
        Args:
            df: Observations DataFrame
            indicator_code: Indicator to extract
            date_col: Date column name
            
        Returns:
            Time series DataFrame
        """
        ts = df[df['indicator_code'] == indicator_code].copy()
        ts = ts[[date_col, 'value_numeric']].sort_values(date_col)
        ts = ts.rename(columns={'value_numeric': indicator_code})
        ts = ts.set_index(date_col)
        return ts
    
    def merge_indicators(self, df: pd.DataFrame, 
                        indicator_codes: List[str]) -> pd.DataFrame:
        """
        Merge multiple indicators into wide format
        
        Args:
            df: Observations DataFrame
            indicator_codes: List of indicators to merge
            
        Returns:
            Wide format DataFrame
        """
        result = pd.DataFrame()
        
        for code in indicator_codes:
            ts = self.create_time_series(df, code)
            if result.empty:
                result = ts
            else:
                result = result.join(ts, how='outer')
        
        return result
    
    def calculate_growth_rates(self, df: pd.DataFrame, 
                              column: str) -> pd.Series:
        """
        Calculate year-over-year growth rates
        
        Args:
            df: Time series DataFrame
            column: Column to calculate growth for
            
        Returns:
            Growth rate series
        """
        return df[column].pct_change() * 100
    
    def fill_missing_dates(self, df: pd.DataFrame, 
                          freq: str = 'YS') -> pd.DataFrame:
        """
        Fill missing dates in time series
        
        Args:
            df: Time series DataFrame with datetime index
            freq: Frequency for date range
            
        Returns:
            DataFrame with filled dates
        """
        if df.empty:
            return df
        
        date_range = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq=freq
        )
        
        return df.reindex(date_range)
    
    def add_event_features(self, ts_df: pd.DataFrame, 
                          events_df: pd.DataFrame,
                          indicator_code: str,
                          impact_links: pd.DataFrame) -> pd.DataFrame:
        """
        Add event-based features to time series
        
        Args:
            ts_df: Time series DataFrame
            events_df: Events DataFrame
            indicator_code: Target indicator
            impact_links: Impact relationships
            
        Returns:
            DataFrame with event features
        """
        result = ts_df.copy()
        
        # Filter relevant impacts
        relevant_links = impact_links[
            impact_links['related_indicator'] == indicator_code
        ]
        
        # Add event impact columns
        for _, link in relevant_links.iterrows():
            event_id = link['parent_id']
            event = events_df[events_df['record_id'] == event_id]
            
            if not event.empty:
                event_date = event.iloc[0]['event_date']
                lag_months = link['lag_months']
                
                col_name = f"event_{event_id}_impact"
                result[col_name] = 0
                
                # Mark impact starting after lag period
                if pd.notna(event_date):
                    impact_start = event_date + pd.DateOffset(months=lag_months)
                    result.loc[result.index >= impact_start, col_name] = 1
        
        return result
    
    def get_summary_stats(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for dataset
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary of summary statistics
        """
        stats = {
            'total_records': len(df),
            'date_range': (df.index.min(), df.index.max()) if isinstance(df.index, pd.DatetimeIndex) else None,
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_summary': df.describe().to_dict() if not df.empty else {}
        }
        return stats
