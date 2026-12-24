# Week 02: Study-time statistics

## Purpose and limitations
This project explores descriptive statistics, paired relationships and a simple gradient-descent experiment. It is a teaching example, not a causal study. Eight fictional observations cannot establish how study time affects real quiz performance. The one-weight model has no intercept and is not intended as a predictive assessment.

## Plan
Input: eight paired study hours and quiz marks. Expected output: summary statistics, covariance, correlation, dot product, loss curves and test evidence. First compute normal statistics, then change one value to an outlier and test a constant vector. Finally compare gradient descent at 0.01, 0.1 and 0.5 from the same starting weight. NumPy supports numerical operations; Matplotlib saves the plot.

## Data provenance
The eight fictional paired values are the sample supplied in the assignment. No external data is required. The outlier and constant-vector cases are deliberately constructed.

## Setup and execution
Install Python 3, open a terminal in this folder and run:

```sh
python -m venv .venv
```

Activate the environment: on Windows PowerShell use `.venv\\Scripts\\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`. Then:

```sh
python -m pip install -r requirements.txt
python study_time_statistics.py
```

The script prints the normal, outlier and constant statistics and three learning-rate results. It writes `outputs/actual_output.txt`, `outputs/gradient_descent_loss.png`, `outputs/gradient_descent_history.csv` and `outputs/test_report.csv`. The history includes iteration 0 and 100 updates for each rate. See `calculation_steps.md` for hand calculations and the model equations.

## Conventions
Population variance and covariance divide by n; sample versions divide by n-1. Standard deviations are square roots of the corresponding variances. Pearson correlation is undefined when either input has zero standard deviation; the script reports this rather than dividing by zero. Numeric tests use relative and absolute tolerances of 1e-9.

## Observations from the run
- Normal mean is 2.8125 hours and median is 2.75 hours. The sample has a strong positive correlation (about 0.995), but this does not establish causation.
- Replacing 5 with 25 increases the mean to 5.3125 and population variance to 56.246094, while the median stays 2.75. The changed value is intentionally unrealistic for daily study hours and illustrates sensitivity to extreme values.
- The constant vector has zero variance and undefined correlation. All three tested rates reduced loss in this scaled, single-weight model; 0.1 and 0.5 reach nearly the same loss after 100 steps. This does not guarantee stability for other data or models.

## Walkthrough requirement
The original Sheet 3 inputs and code were not supplied. The `walkthrough/` folder documents this pending requirement. Reproduce the exact Sheet 3 example there and save its output before submitting. The independent practical is fully implemented in the main script.

## Test report
The script executes tests and writes their observed results to `outputs/test_report.csv`. Check this file after running. The report is generated, not pre-marked.
