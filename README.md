# TestEvaluation
A robust A/B testing package for continuous and binary metrics with time series analysis

## Features

### Core Functionality ✅
* **Continuous metrics**: Bootstrapped p-values, confidence intervals, and quantile treatment effects
* **Binary metrics**: Frequentist p-values and confidence intervals using proportions z-test  
* **Time series analysis**: P-value trends and metric performance over time
* **Robust statistics**: Uses bootstrapping for better handling of non-normal distributions
* **Input validation**: Comprehensive error handling and data validation
* **Type safety**: Full type hints and proper error messages

### Recent Improvements (v2.0.0)
* ✅ Fixed critical data processing bug
* ✅ Added proper resource management for multiprocessing
* ✅ Implemented base class with common functionality
* ✅ Added comprehensive input validation and error handling
* ✅ Standardized docstrings and code formatting
* ✅ Replaced deprecated pandas methods
* ✅ Created proper package structure with configuration module
* ✅ Enhanced time series analysis with better visualization

## Quick Start

```python
from src import ContinuousTestEval, BinaryTestEval, TimeSeriesTestEval
import numpy as np

# Continuous A/B test
control_data = np.random.normal(0, 1, 1000)
test_data = np.random.normal(0.1, 1, 1000)

test_instance = ContinuousTestEval(control_data, test_data)
p_value = test_instance.continuous_pval(n=10000)
ci_lower, ci_upper = test_instance.mean_diff_continuous_ci()

# Binary A/B test  
control_binary = np.random.binomial(1, 0.1, 1000)
test_binary = np.random.binomial(1, 0.12, 1000)

binary_test = BinaryTestEval(control_binary, test_binary)
binary_p_value = binary_test.binary_pval()

# Time series analysis
# ts_eval = TimeSeriesTestEval(control_df, test_df)
# ts_eval.pvalue_viz()
```

## Planned Enhancements
* Bayesian A/B testing methods
* Advanced pretesting functionality  
* More sophisticated time series analysis
* Integration with common data science workflows
