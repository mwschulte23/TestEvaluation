"""
Time Series A/B Testing Analysis

This module provides functionality for analyzing A/B test results over time,
including p-value trends and metric performance visualization.

Author: michael.schulte
"""

import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
from pandas.plotting import register_matplotlib_converters
from typing import Optional, Tuple
import warnings

from .test_evaluation import ContinuousTestEval
from .config import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    FIGURE_SIZE,
    CONTROL_COLOR,
    TEST_COLOR,
    ALPHA_LINE_STYLE,
    DEFAULT_ALPHA
)

register_matplotlib_converters()


class TimeSeriesTestEval:
    """Class to examine A/B testing performance over time."""
    
    def __init__(self, control: pd.DataFrame, test: pd.DataFrame):
        """
        Initialize time series test evaluation.
        
        Args:
            control: Control group DataFrame with 'data' and 'date' columns
            test: Test group DataFrame with 'data' and 'date' columns
            
        Raises:
            ValueError: If DataFrames don't have required structure
        """
        self.control = control
        self.test = test
        self._validate_inputs()
    
    def _validate_inputs(self) -> None:
        """Validate input DataFrames have correct structure."""
        if not isinstance(self.control, pd.DataFrame) or not isinstance(self.test, pd.DataFrame):
            raise ValueError('Control and test data must be pandas DataFrames')
        
        if self.control.shape[1] != 2 or self.test.shape[1] != 2:
            raise ValueError('Control and test data must have exactly two columns')
        
        required_cols = ['data', 'date']
        if not all(col in self.control.columns for col in required_cols):
            raise ValueError('Control DataFrame must have "data" and "date" columns')
        if not all(col in self.test.columns for col in required_cols):
            raise ValueError('Test DataFrame must have "data" and "date" columns')
        
        # Ensure date columns are datetime
        if not pd.api.types.is_datetime64_any_dtype(self.control['date']):
            warnings.warn("Converting control 'date' column to datetime")
            self.control['date'] = pd.to_datetime(self.control['date'])
        if not pd.api.types.is_datetime64_any_dtype(self.test['date']):
            warnings.warn("Converting test 'date' column to datetime")
            self.test['date'] = pd.to_datetime(self.test['date'])
    
    def __repr__(self) -> str:
        """String representation of the class."""
        return 'Class to examine A/B testing over time'
    
    def pvalue_df(self, bootstrap_n: int = 400) -> pd.DataFrame:
        """
        Calculate cumulative p-values over time.
        
        Args:
            bootstrap_n: Number of bootstrap iterations for p-value calculation
            
        Returns:
            DataFrame with dates and corresponding cumulative p-values
        """
        if bootstrap_n <= 0:
            raise ValueError("Bootstrap iterations must be positive")
        
        temp_ctrl = self.control.copy()
        temp_test = self.test.copy()
        
        date_list = []
        pval_list = []
        
        unique_dates = sorted(self.control['date'].unique())
        
        for date in unique_dates:
            date_list.append(date)
            
            # Get cumulative data up to current date
            ctrl_cumulative = temp_ctrl[temp_ctrl['date'] <= date]['data']
            test_cumulative = temp_test[temp_test['date'] <= date]['data']
            
            if len(ctrl_cumulative) < 2 or len(test_cumulative) < 2:
                pval_list.append(np.nan)
                continue
            
            try:
                pval_calc = ContinuousTestEval(ctrl_cumulative, test_cumulative)
                pval = pval_calc.continuous_pval(n=bootstrap_n)
                pval_list.append(pval)
            except Exception as e:
                warnings.warn(f"P-value calculation failed for date {date}: {e}")
                pval_list.append(np.nan)
        
        output_df = pd.DataFrame({
            'dates': date_list,
            'pvalues': pval_list
        }).sort_values(by='dates').reset_index(drop=True)
        
        return output_df
    
    def quantiled_treatment_df(self, quantiles: Optional[list] = None) -> pd.DataFrame:
        """
        Calculate quantile treatment effects over time.
        
        Args:
            quantiles: List of quantiles to analyze
            
        Returns:
            DataFrame with quantile treatment analysis
            
        Note:
            This method is currently not implemented (placeholder)
        """
        if quantiles is None:
            quantiles = [0.25, 0.5, 0.75]
        
        # TODO: Implement quantile treatment analysis over time
        warnings.warn("quantiled_treatment_df is not yet implemented")
        return pd.DataFrame()
    
    def pvalue_viz(self, bootstrap_n: int = 400, 
                   alpha_level: float = DEFAULT_ALPHA,
                   figsize: Tuple[int, int] = FIGURE_SIZE) -> None:
        """
        Visualize p-value trends over time.
        
        Args:
            bootstrap_n: Number of bootstrap iterations
            alpha_level: Significance level for horizontal reference line
            figsize: Figure size tuple
        """
        pval_df = self.pvalue_df(bootstrap_n=bootstrap_n)
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Plot p-values
        ax.plot(pval_df['dates'], pval_df['pvalues'], 
                color=CONTROL_COLOR, linewidth=2, label='P-value')
        
        # Add significance level reference line
        ax.axhline(y=alpha_level, linestyle=ALPHA_LINE_STYLE, 
                  linewidth=1, color='black', 
                  label=f'α = {alpha_level}')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('P-value')
        ax.set_title('P-value Trend Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def metric_viz(self, figsize: Tuple[int, int] = FIGURE_SIZE) -> None:
        """
        Visualize metric performance over time for both groups.
        
        Args:
            figsize: Figure size tuple
        """
        # Calculate daily averages
        temp_ctrl = self.control.groupby('date')['data'].mean().reset_index()
        temp_test = self.test.groupby('date')['data'].mean().reset_index()
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        ax.plot(temp_ctrl['date'], temp_ctrl['data'], 
                color=CONTROL_COLOR, linewidth=2, label='Control', marker='o')
        ax.plot(temp_test['date'], temp_test['data'], 
                color=TEST_COLOR, linewidth=2, label='Test', marker='s')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Metric Value')
        ax.set_title('Metric Performance Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def quantiled_treatment_viz(self) -> None:
        """
        Visualize quantile treatment effects over time.
        
        Note:
            This method is currently not implemented (placeholder)
        """
        warnings.warn("quantiled_treatment_viz is not yet implemented")
        return None


def create_sample_time_series_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create sample time series data for testing purposes.
    
    Returns:
        Tuple of (control_df, test_df)
    """
    # Create date range
    dates = [pd.to_datetime('2019-06-01') + dt.timedelta(days=i) for i in range(10)]
    
    # Create repeated dates for multiple observations per day
    dummy_dates = []
    for date in dates:
        dummy_dates.extend([date] * 10000)
    
    # Create sample data
    control_df = pd.DataFrame({
        'data': np.random.normal(0, 2, len(dummy_dates)),
        'date': dummy_dates
    }).sort_values(by='date').reset_index(drop=True)
    
    test_df = pd.DataFrame({
        'data': np.random.random(len(dummy_dates)) * 300,
        'date': dummy_dates
    }).sort_values(by='date').reset_index(drop=True)
    
    return control_df, test_df


# Example usage (commented out for production)
if __name__ == "__main__":
    # Create sample data
    control_data, test_data = create_sample_time_series_data()
    
    # Initialize time series analysis
    ts_eval = TimeSeriesTestEval(control_data, test_data)
    
    # Generate visualizations
    ts_eval.pvalue_viz()
    # ts_eval.metric_viz()