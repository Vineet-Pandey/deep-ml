import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    X = np.asarray(X, dtype = np.float32)
    Y = np.asarray(y, dtype= np.float32)
    n_samples = len(X)

    if Y is not None:
        if len(Y) != n_samples:
            raise ValueError(f" X and Y do not have the same inner dimensions. Expected {n_samples}, got {len(Y)}")
    
    if method == 'batch':
        batch_len = n_samples
    elif method == 'stochastic':
        batch_len = 1
    elif method == 'mini_batch':
        if batch_size < 0:
            raise ValueError(f" Batch size cannot be negative")
        batch_len = batch_size
    
    
    for _ in range(n_epochs):

        for start in range(0,n_samples, batch_len):

            end = start+batch_len
            x_i = X[start:end]
            y_i = Y[start:end]
            n = len(x_i)

            z_i = weights @ x_i.T

            error = z_i - y_i

            grad = (2/n) * x_i.T @ error

            weights -= learning_rate*grad
    
    return weights



