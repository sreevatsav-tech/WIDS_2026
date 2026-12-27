# Week 2 – Part A: Predictions

Roll Number: 25B1024

## 1. Polynomial Degree

I think that when the polynomial degree is low, the model
will be too simple to capture the actual curve. So, I
expect the squared bias to be high and the variance
to be low initially. As the degree increases, the model
should be able to fit the curve better, reducing the
bias, but the variance should increase as the model
becomes more sensitive to the training data.

I expect the total error to decrease initially and then
increase at higher degrees due to overfitting.

## 2. Lasso Regularization

I think that when lambda is small, most of the
coefficients will remain nonzero because the penalty is
weak. As lambda increases, more coefficients should
become zero. At higher values of lambda, even some
important features might be removed, so the number of
nonzero coefficients should decrease.