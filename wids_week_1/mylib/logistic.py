import numpy as np


def sigmoid(z):
    """Calculate sigmoid probabilities."""
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def logistic_loss(X, y, theta):
    """Calculate numerically stable logistic loss."""
    z = X @ theta
    return np.mean(np.logaddexp(0, z) - y * z)


def logistic_gradient(X, y, theta):
    """Calculate logistic regression gradient."""
    n = len(y)
    p = sigmoid(X @ theta)

    return X.T @ (p - y) / n


def logistic_gradient_descent(X, y, eta=0.5, iterations=10000):
    """Perform logistic regression gradient descent."""
    theta = np.zeros(X.shape[1])

    for _ in range(iterations):
        theta -= eta * logistic_gradient(X, y, theta)

    return theta