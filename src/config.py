"""Configuration constants for test evaluation package."""

import numpy as np

# Default sample data for testing
DEFAULT_CONTROL = np.random.normal(0, 1, 1000)
DEFAULT_TEST = np.random.lognormal(0, 1, 1000)

# Default quantiles for quantile regression
DEFAULT_QUANTILES = np.arange(0.1, 1, 0.2)

# Statistical constants
DEFAULT_ALPHA = 0.05
DEFAULT_CI = 0.95
DEFAULT_BOOTSTRAP_ITERATIONS = 1000

# Visualization constants
FIGURE_SIZE = (10, 6)
CONTROL_COLOR = 'blue'
TEST_COLOR = 'red'
ALPHA_LINE_STYLE = '--'