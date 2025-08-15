"""
A/B Testing Package for Continuous and Binary Metrics

This module provides classes for statistical testing of A/B experiments
using bootstrapping and other robust methods.

Author: michael.schulte
Created: Mon Jul 15 14:51:05 2019
Refactored: 2025
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import multiprocessing
from abc import ABC, abstractmethod
from typing import Union, Tuple, Optional, List
import warnings

from .config import (
    DEFAULT_BOOTSTRAP_ITERATIONS, 
    DEFAULT_CI, 
    CONTROL_COLOR, 
    TEST_COLOR
)


class BaseTestEval(ABC):
    """Base class for A/B test evaluation with common functionality."""
    
    def __init__(self, control: Union[np.ndarray, list, pd.Series], 
                 test: Union[np.ndarray, list, pd.Series]):
        """
        Initialize test evaluation with control and test data.
        
        Args:
            control: Control group data
            test: Test group data
            
        Raises:
            ValueError: If input data is empty or invalid
        """
        self.control = control
        self.test = test
        self._validate_inputs()
    
    def _validate_inputs(self) -> None:
        """Validate input data for basic requirements."""
        if len(self.control) == 0 or len(self.test) == 0:
            raise ValueError("Control and test data cannot be empty")
        
        # Check for all NaN values
        control_array = np.array(self.control)
        test_array = np.array(self.test)
        
        if np.all(np.isnan(control_array)) or np.all(np.isnan(test_array)):
            raise ValueError("Data cannot contain all NaN values")
    
    @property
    def data_prep(self) -> Tuple[np.ndarray, np.ndarray]:
        """Convert data to numpy arrays for consistency."""
        control = np.array(self.control) if not isinstance(self.control, np.ndarray) else self.control
        test = np.array(self.test) if not isinstance(self.test, np.ndarray) else self.test
        
        # Remove NaN values with warning
        control_clean = control[~np.isnan(control)]
        test_clean = test[~np.isnan(test)]
        
        if len(control_clean) < len(control) or len(test_clean) < len(test):
            warnings.warn("NaN values detected and removed from data")
        
        return control_clean, test_clean
    
    @abstractmethod
    def __repr__(self) -> str:
        """String representation of the class."""
        pass


class ContinuousTestEval(BaseTestEval):
    """Class for A/B testing on continuous data using bootstrapping methods."""
    
    def __repr__(self) -> str:
        """String representation of the class."""
        return 'Class for A/B testing on continuous data'
    
    def _multiprocess_pval_loop(self, args: Tuple) -> float:
        """
        Multiprocessing worker for p-value calculation.
        
        Args:
            args: Tuple containing (combined_df, control_size, test_size)
            
        Returns:
            Absolute t-statistic from bootstrap sample
        """
        df, ctrl_size, test_size = args
        ctrl_boot = df.sample(ctrl_size, replace=True)
        test_boot = df.sample(test_size, replace=True)
        boot_t = np.abs(stats.ttest_ind(ctrl_boot, test_boot)[0])
        return boot_t
    
    def continuous_pval(self, n: int = DEFAULT_BOOTSTRAP_ITERATIONS) -> float:
        """
        Calculate bootstrapped p-value for continuous variables using permutation method.
        
        Args:
            n: Number of bootstrap iterations (higher = more accurate, more expensive)
            
        Returns:
            P-value from bootstrapping procedure
            
        Raises:
            ValueError: If n is not positive
        """
        if n <= 0:
            raise ValueError("Number of iterations must be positive")
        
        control, test = self.data_prep
        
        if len(control) < 2 or len(test) < 2:
            raise ValueError("Need at least 2 observations in each group")
        
        t_stat = stats.ttest_ind(control, test)[0]
        df = pd.DataFrame({'data': np.append(control, test)})
        
        with multiprocessing.Pool() as pool:
            diff = pool.map(self._multiprocess_pval_loop, 
                          [(df, control.shape[0], test.shape[0]) for _ in range(n)])
        
        p_val = np.mean(np.where(np.abs(t_stat) < diff, 1, 0))
        return p_val
    
    def _multiprocess_ci_loop(self, args: Tuple) -> float:
        """
        Multiprocessing worker for confidence interval calculation.
        
        Args:
            args: Tuple containing (control_df, test_df)
            
        Returns:
            Mean difference from bootstrap sample
        """
        control_df, test_df = args
        boot_c = control_df.sample(len(control_df), replace=True)
        boot_t = test_df.sample(len(test_df), replace=True)
        boot_diff = boot_t['data'].mean() - boot_c['data'].mean()
        return boot_diff
    
    def mean_diff_continuous_ci(self, n: int = DEFAULT_BOOTSTRAP_ITERATIONS, 
                               ci: float = DEFAULT_CI) -> Tuple[float, float]:
        """
        Calculate bootstrapped confidence interval for mean difference.
        
        Args:
            n: Number of bootstrap iterations
            ci: Confidence interval level (e.g., 0.95 for 95%)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
            
        Raises:
            ValueError: If parameters are invalid
        """
        if n <= 0:
            raise ValueError("Number of iterations must be positive")
        if not 0 < ci < 1:
            raise ValueError("Confidence interval must be between 0 and 1")
        
        control, test = self.data_prep
        
        c_df = pd.DataFrame({'data': control})
        t_df = pd.DataFrame({'data': test})
        
        with multiprocessing.Pool() as pool:
            sample_means = pool.map(self._multiprocess_ci_loop, 
                                  [(c_df, t_df) for _ in range(n)])
        
        alpha = ((1 - ci) * 100) / 2
        lb = np.percentile(sample_means, alpha)
        ub = np.percentile(sample_means, 100 - alpha)
        
        return lb, ub
    
    def quant_reg(self, quantiles: List[float], viz: bool = False) -> pd.DataFrame:
        """
        Perform quantile treatment effect analysis on test & control sets.
        
        Args:
            quantiles: List of quantiles to analyze
            viz: Whether to output visualization
            
        Returns:
            DataFrame with quantiles and associated p-values
            
        Raises:
            ValueError: If quantiles are invalid
        """
        if not all(0 <= q <= 1 for q in quantiles):
            raise ValueError("All quantiles must be between 0 and 1")
        
        control, test = self.data_prep
        
        c_df = pd.DataFrame({'data': control, 'label': 'control'})
        t_df = pd.DataFrame({'data': test, 'label': 'test'})
        comb_df = pd.concat([c_df, t_df], ignore_index=True)
        
        X = pd.get_dummies(comb_df['label'], drop_first=True)
        y = comb_df['data']
        
        pvalues = []
        for q in quantiles:
            model = sm.QuantReg(y, sm.add_constant(X))
            result = model.fit(q=q, kernel='gau')
            pvalues.append(result.pvalues[1])
        
        out_df = pd.DataFrame({
            'quantile': [f'{q:.2f}' for q in quantiles],
            'p-values': pvalues
        })
        
        if viz:
            self._plot_distributions()
        
        return out_df
    
    def _plot_distributions(self) -> None:
        """Plot KDE distributions of control and test groups."""
        control, test = self.data_prep
        
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        sns.kdeplot(control, color=CONTROL_COLOR, ax=ax, label='Control')
        sns.kdeplot(test, color=TEST_COLOR, alpha=0.5, ax=ax, label='Test')
        ax.legend()
        plt.show()


class BinaryTestEval(BaseTestEval):
    """Class for A/B testing on binary data."""
    
    def __repr__(self) -> str:
        """String representation of the class."""
        return 'Class for A/B testing on binary data'
    
    def _validate_inputs(self) -> None:
        """Validate that inputs are binary data."""
        super()._validate_inputs()
        
        control_array = np.array(self.control)
        test_array = np.array(self.test)
        
        # Check if data is binary (0s and 1s only)
        if not all(val in [0, 1] for val in control_array if not np.isnan(val)):
            raise ValueError("Control data must be binary (0s and 1s)")
        if not all(val in [0, 1] for val in test_array if not np.isnan(val)):
            raise ValueError("Test data must be binary (0s and 1s)")
    
    def binary_pval(self) -> float:
        """
        Calculate p-value for binary metrics using proportions z-test.
        
        Returns:
            P-value from proportions test
        """
        control, test = self.data_prep
        
        if len(control) == 0 or len(test) == 0:
            raise ValueError("Need observations in both groups")
        
        count = np.array([control.sum(), test.sum()])
        nobs = np.array([control.shape[0], test.shape[0]])
        
        pval = sm.stats.proportions_ztest(count, nobs)[1]
        return pval
    
    def binary_ci(self, ci: float = DEFAULT_CI) -> Tuple[float, float]:
        """
        Calculate confidence interval for difference in proportions.
        
        Args:
            ci: Confidence interval level
            
        Returns:
            Tuple of (lower_bound, upper_bound)
            
        Raises:
            ValueError: If ci is not between 0 and 1
        """
        if not 0 < ci < 1:
            raise ValueError("Confidence interval must be between 0 and 1")
        
        control, test = self.data_prep
        
        cp = np.mean(control)
        tp = np.mean(test)
        
        c_var = (cp * (1 - cp)) / control.shape[0]
        t_var = (tp * (1 - tp)) / test.shape[0]
        
        z_score = stats.norm.ppf(1 - (1 - ci) / 2)
        margin_error = z_score * np.sqrt(c_var + t_var)
        
        diff = tp - cp
        lb = diff - margin_error
        ub = diff + margin_error
        
        return lb, ub