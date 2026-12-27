import numpy as np

def l2_norm(theta):
    """Calculate the L2 norm of a vector."""
    return np.linalg.norm(theta)


def relative_error(analytical, numerical):
    """Calculate relative error between two gradients."""
    return (
        np.linalg.norm(analytical - numerical)
        / (np.linalg.norm(analytical) + np.linalg.norm(numerical) + 1e-12)
    )


def numerical_gradient(f, theta, eps=1e-5):
    """Calculate gradient using finite differences."""
    grad = np.zeros_like(theta, dtype=float)

    for i in range(len(theta)):
        theta_plus = theta.copy()
        theta_minus = theta.copy()

        theta_plus[i] += eps
        theta_minus[i] -= eps

        grad[i] = (f(theta_plus) - f(theta_minus)) / (2 * eps)

    return grad