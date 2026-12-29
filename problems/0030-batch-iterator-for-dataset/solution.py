import numpy as np

def batch_iterator(X, y=None, batch_size=64):
    # Your code here
    if batch_size<0:
        raise ValueError(f" batch size must be positive, got {batch_size}")
    X = np.asarray(X)
    n_samples = len(X)

    if y is not None:
        y = np.asarray(y)

        if len(y)!=n_samples:
            raise ValueError(f" y must have the same length as number of features. Got {len(y)} need {n_samples}")

    for start in range(0, n_samples, batch_size):
        end = start + batch_size
        X_batch = X[start:end]

        if y is None:
            yield X_batch.tolist()
        else:
            yield [X_batch.tolist(),y[start:end].tolist()]