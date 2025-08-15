"""
TestEvaluation: A/B Testing Package for Continuous and Binary Metrics

This package provides robust A/B testing functionality using bootstrapping
and other statistical methods for both continuous and binary metrics.

Main Classes:
    - ContinuousTestEval: For continuous metric A/B testing
    - BinaryTestEval: For binary metric A/B testing  
    - TimeSeriesTestEval: For time-series A/B test analysis

Example:
    >>> from src import ContinuousTestEval
    >>> test_instance = ContinuousTestEval(control_data, test_data)
    >>> p_value = test_instance.continuous_pval(n=10000)
"""

from .test_evaluation import ContinuousTestEval, BinaryTestEval, BaseTestEval
from .time_series_view import TimeSeriesTestEval, create_sample_time_series_data
from .config import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_CI,
    DEFAULT_ALPHA,
    DEFAULT_QUANTILES,
    FIGURE_SIZE,
    CONTROL_COLOR,
    TEST_COLOR
)

__version__ = "2.0.0"
__author__ = "michael.schulte"
__email__ = "michael.schulte@example.com"

__all__ = [
    "ContinuousTestEval",
    "BinaryTestEval", 
    "BaseTestEval",
    "TimeSeriesTestEval",
    "create_sample_time_series_data",
    "DEFAULT_BOOTSTRAP_ITERATIONS",
    "DEFAULT_CI",
    "DEFAULT_ALPHA",
    "DEFAULT_QUANTILES",
    "FIGURE_SIZE",
    "CONTROL_COLOR",
    "TEST_COLOR"
]