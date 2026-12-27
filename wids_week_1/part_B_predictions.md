# Part B — Predictions

## 1. Ridge Regression

I predict that Ridge regularization will change the coefficients of x3 and x4 more than the other coefficients. This is because these features are highly correlated, which can make their OLS coefficients unstable. Ridge should reduce the magnitude of these coefficients.

## 2. Separable Data

I predict that the L2 norm of the logistic regression weights will continue to increase as gradient descent runs for more iterations. Since the data is linearly separable, increasing the weight magnitude can continue reducing the loss, even after the data points are correctly classified.