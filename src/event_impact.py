"""
Event impact modeling utilities
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional


class EventImpactModeler:
    """Model the impact of events on financial inclusion indicators"""
    
    def __init__(self):
        self.impact_magnitude_map = {
            'high': 5.0,    # 5 percentage points
            'medium': 3.0,  # 3 percentage points
            'low': 1.0      # 1 percentage point
        }
        
    def create_event_indicator_matrix(self, events_df: pd.DataFrame,
                                     impact_links: pd.DataFrame,
                                     indicators: List[str]) -> pd.DataFrame:
        """
        Create event-indicator association matrix
        
        Args:
            events_df: Events DataFrame
            impact_links: Impact relationships
            indicators: List of indicator codes
            
        Returns:
            Matrix with events as rows, indicators as columns
        """
        # Get unique events
        event_ids = events_df['record_id'].unique()
        
        # Initialize matrix
        matrix = pd.DataFrame(0.0, index=event_ids, columns=indicators)
        
        # Fill in impacts
        for _, link in impact_links.iterrows():
            event_id = link['parent_id']
            indicator = link['related_indicator']
            
            if event_id in event_ids and indicator in indicators:
                # Calculate numeric impact value
                magnitude = link['impact_magnitude']
                direction = link['impact_direction']
                
                impact_value = self.impact_magnitude_map.get(magnitude, 0)
                if direction == 'negative':
                    impact_value = -impact_value
                elif direction == 'neutral':
                    impact_value = 0
                
                matrix.loc[event_id, indicator] = impact_value
        
        # Add event names for readability
        event_names = events_df.set_index('record_id')['notes'].to_dict()
        matrix.index = [event_names.get(eid, f"Event {eid}") for eid in matrix.index]
        
        return matrix
    
    def estimate_event_impact(self, event_id: int, indicator_code: str,
                            impact_links: pd.DataFrame) -> Dict:
        """
        Estimate the impact of an event on an indicator
        
        Args:
            event_id: Event record ID
            indicator_code: Target indicator
            impact_links: Impact relationships
            
        Returns:
            Dictionary with impact details
        """
        link = impact_links[
            (impact_links['parent_id'] == event_id) &
            (impact_links['related_indicator'] == indicator_code)
        ]
        
        if link.empty:
            return {
                'has_impact': False,
                'magnitude': 0,
                'direction': 'neutral',
                'lag_months': 0
            }
        
        link = link.iloc[0]
        magnitude_numeric = self.impact_magnitude_map.get(link['impact_magnitude'], 0)
        
        if link['impact_direction'] == 'negative':
            magnitude_numeric = -magnitude_numeric
        
        return {
            'has_impact': True,
            'magnitude': magnitude_numeric,
            'magnitude_category': link['impact_magnitude'],
            'direction': link['impact_direction'],
            'lag_months': link['lag_months'],
            'evidence_basis': link['evidence_basis'],
            'confidence': link['confidence']
        }
    
    def calculate_cumulative_impact(self, events_df: pd.DataFrame,
                                   impact_links: pd.DataFrame,
                                   indicator_code: str,
                                   start_date: pd.Timestamp,
                                   end_date: pd.Timestamp) -> float:
        """
        Calculate cumulative impact of all events on an indicator
        
        Args:
            events_df: Events DataFrame
            impact_links: Impact relationships
            indicator_code: Target indicator
            start_date: Start of period
            end_date: End of period
            
        Returns:
            Cumulative impact value
        """
        cumulative = 0.0
        
        # Filter events in date range
        relevant_events = events_df[
            (events_df['event_date'] >= start_date) &
            (events_df['event_date'] <= end_date)
        ]
        
        for _, event in relevant_events.iterrows():
            impact = self.estimate_event_impact(
                event['record_id'],
                indicator_code,
                impact_links
            )
            
            if impact['has_impact']:
                # Check if enough time has passed for impact to manifest
                months_since = (end_date.year - event['event_date'].year) * 12 + \
                              (end_date.month - event['event_date'].month)
                
                if months_since >= impact['lag_months']:
                    cumulative += impact['magnitude']
        
        return cumulative
    
    def get_impact_timeline(self, event_id: int, events_df: pd.DataFrame,
                          impact_links: pd.DataFrame,
                          indicator_code: str,
                          months_ahead: int = 36) -> pd.DataFrame:
        """
        Generate impact timeline for an event
        
        Args:
            event_id: Event record ID
            events_df: Events DataFrame
            impact_links: Impact relationships
            indicator_code: Target indicator
            months_ahead: Number of months to project
            
        Returns:
            DataFrame with monthly impact values
        """
        event = events_df[events_df['record_id'] == event_id]
        if event.empty:
            return pd.DataFrame()
        
        event_date = event.iloc[0]['event_date']
        impact = self.estimate_event_impact(event_id, indicator_code, impact_links)
        
        if not impact['has_impact']:
            return pd.DataFrame()
        
        # Create timeline
        dates = pd.date_range(
            start=event_date,
            periods=months_ahead,
            freq='MS'
        )
        
        timeline = pd.DataFrame({
            'date': dates,
            'months_since_event': range(months_ahead),
            'impact_value': 0.0
        })
        
        # Apply impact after lag period
        lag = impact['lag_months']
        timeline.loc[timeline['months_since_event'] >= lag, 'impact_value'] = impact['magnitude']
        
        return timeline
    
    def create_impact_summary(self, events_df: pd.DataFrame,
                            impact_links: pd.DataFrame,
                            indicators: List[str]) -> pd.DataFrame:
        """
        Create summary table of all event impacts
        
        Args:
            events_df: Events DataFrame
            impact_links: Impact relationships
            indicators: List of indicator codes
            
        Returns:
            Summary DataFrame
        """
        summaries = []
        
        for _, event in events_df.iterrows():
            event_id = event['record_id']
            event_name = event['notes']
            event_date = event['event_date']
            event_category = event['category']
            
            for indicator in indicators:
                impact = self.estimate_event_impact(event_id, indicator, impact_links)
                
                if impact['has_impact']:
                    summaries.append({
                        'event_id': event_id,
                        'event_name': event_name,
                        'event_date': event_date,
                        'event_category': event_category,
                        'indicator': indicator,
                        'impact_magnitude': impact['magnitude'],
                        'impact_direction': impact['direction'],
                        'lag_months': impact['lag_months'],
                        'evidence_basis': impact['evidence_basis'],
                        'confidence': impact['confidence']
                    })
        
        return pd.DataFrame(summaries)
