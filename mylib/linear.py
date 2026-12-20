import numpy as np


def ols(X, y):
    """Calculate OLS coefficients."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def condition_number(X):
    """Calculate condition number of X.T @ X."""
    return np.linalg.cond(X.T @ X)


def estimate_variance(X, y, theta):
    """Calculate MLE and unbiased noise variance estimates."""
    residuals = y - X @ theta
    rss = np.sum(residuals ** 2)

    n, d = X.shape

    mle = rss / n
    unbiased = rss / (n - d)

    return mle, unbiased


def ridge(X, y, lam=1.0):
    """Calculate Ridge coefficients."""
    d = X.shape[1]
    return np.linalg.solve(
        X.T @ X + lam * np.eye(d),
        X.T @ y
    )


def linear_loss(X, y, theta):
    """Calculate linear regression loss."""
    n = len(y)
    return np.sum((y - X @ theta) ** 2) / (2 * n)


def linear_gradient(X, y, theta):
    """Calculate gradient of linear regression loss."""
    n = len(y)
    return X.T @ (X @ theta - y) / n


def gradient_descent(X, y, eta, max_iter=300000, tol=1e-6):
    """Perform gradient descent for linear regression."""
    theta = np.zeros(X.shape[1])

    for iteration in range(max_iter):
        grad = linear_gradient(X, y, theta)
        theta -= eta * grad

        if np.linalg.norm(grad) < tol:
            return theta, iteration + 1, np.linalg.norm(grad)

    return theta, max_iter, np.linalg.norm(
        linear_gradient(X, y, theta)
    )