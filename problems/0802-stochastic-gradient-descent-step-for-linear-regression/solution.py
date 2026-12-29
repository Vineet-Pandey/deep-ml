import numpy as np

def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
    n_samples = len(X)

    if y is not None:
        if len(y)!=n_samples:
            raise ValueError(f"X and Y value mismatch. Need {n_samples}, got {len(y)}")
    for step in range(n_iter):
        idx = step % n_samples
        x_i = X[idx]
        y_i = y[idx]
        z = x_i @ weights
        error = z-y_i
        # dz = (2/n_samples)*(y_i-pred)*pred*(1-pred)
        # dw = x_i.T @ dz
        dL = 2*error*x_i

        weights -= learning_rate*dL
    
    return weights.tolist()






