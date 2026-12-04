# Linear and Logistic Regression from Scratch

**CMOR 438: Machine Learning Algorithms, Rice University, Fall 2025**

The course asked each team to build a small machine learning library, `rice_ml`, using only NumPy, and to test every model. This folder contains my part: **linear regression and logistic regression**, with their unit tests and worked examples. The full team library, covering KNN, trees, ensembles, neural networks, PCA, DBSCAN and more, is at [github.com/Monicaa718/cmor438](https://github.com/Monicaa718/cmor438).

## What is here

**`LinearRegression`** (`src/rice_ml/supervised_learning/linear_regression.py`)
- Ordinary least squares, with or without an intercept.
- Goes beyond prediction to inference: residuals, R² and adjusted R², standard errors, t-statistics, the F-statistic, and a printed summary table in the style of a statistics package.

**`LogisticRegression`** (`src/rice_ml/supervised_learning/logistic_regression.py`)
- Binary classification fitted by gradient descent on the log loss, with a learning rate, an iteration limit and a convergence tolerance.
- A numerically stable sigmoid and clipped log loss. Records the loss at every step so convergence can be checked.
- `predict_proba`, `predict` with an adjustable threshold, `accuracy` and `log_loss`.

**Tests** (`tests/`, 12 in total). These check exact recovery of known coefficients, multivariate fits, the no-intercept case, output shapes, metric values, errors on unfitted models, valid probabilities, high training accuracy on separable data, and that the loss decreases during training.

**Examples** (`notebooks/`)
- Linear regression on the scikit-learn *diabetes* data (442 patients, 10 features): exploration, an 80/20 split, test R² and RMSE, and a plot of predicted against true values.
- Logistic regression on the *breast cancer* data (569 samples, 30 features): standardisation, a stratified split, a confusion matrix, an ROC curve and the learning curve.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
cd notebooks && jupyter notebook
```

## Credit

Team: Amy Xing, Benjamin Mao, Cynthia Liu, Monica Liu, Xinlin Wang. Instructor: Dr. Randy R. Davila. The files in this folder are my contribution, copied from the team repository and reorganised to stand alone.
