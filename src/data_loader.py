"""
Data loading utilities for Ethiopia Financial Inclusion project
"""

import pandas as pd
import os
from typing import Tuple, Optional


class DataLoader:
    """Load and manage Ethiopia financial inclusion datasets"""
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize DataLoader
        
        Args:
            data_dir: Directory containing raw data files
        """
        self.data_dir = data_dir
        
    def load_unified_data(self) -> pd.DataFrame:
        """
        Load the unified Ethiopia FI dataset
        
        Returns:
            DataFrame with all records
        """
        file_path = os.path.join(self.data_dir, "ethiopia_fi_unified_data.csv")
        df = pd.read_csv(file_path)
        
        # Convert date columns
        date_cols = ['observation_date', 'event_date', 'start_date', 'end_date', 'collection_date']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        return df
    
    def load_impact_links(self) -> pd.DataFrame:
        """
        Load impact links dataset
        
        Returns:
            DataFrame with event-indicator relationships
        """
        file_path = os.path.join(self.data_dir, "ethiopia_fi_impact_links.csv")
        return pd.read_csv(file_path)
    
    def load_reference_codes(self) -> pd.DataFrame:
        """
        Load reference codes
        
        Returns:
            DataFrame with valid categorical values
        """
        file_path = os.path.join(self.data_dir, "reference_codes.csv")
        return pd.read_csv(file_path)
    
    def get_observations(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Filter for observation records only
        
        Args:
            df: Input DataFrame (loads if None)
            
        Returns:
            DataFrame with only observations
        """
        if df is None:
            df = self.load_unified_data()
        return df[df['record_type'] == 'observation'].copy()
    
    def get_events(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Filter for event records only
        
        Args:
            df: Input DataFrame (loads if None)
            
        Returns:
            DataFrame with only events
        """
        if df is None:
            df = self.load_unified_data()
        return df[df['record_type'] == 'event'].copy()
    
    def get_targets(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Filter for target records only
        
        Args:
            df: Input DataFrame (loads if None)
            
        Returns:
            DataFrame with only targets
        """
        if df is None:
            df = self.load_unified_data()
        return df[df['record_type'] == 'target'].copy()
    
    def get_indicator_data(self, indicator_code: str, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Get all observations for a specific indicator
        
        Args:
            indicator_code: Code of the indicator
            df: Input DataFrame (loads if None)
            
        Returns:
            DataFrame with indicator observations
        """
        obs = self.get_observations(df)
        return obs[obs['indicator_code'] == indicator_code].sort_values('observation_date')
    
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all datasets
        
        Returns:
            Tuple of (unified_data, impact_links, reference_codes)
        """
        return (
            self.load_unified_data(),
            self.load_impact_links(),
            self.load_reference_codes()
        )
