import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    ## push the features thru initial weights to check the output
    X = np.asarray(features, dtype=float)
    Y = np.asarray(labels, dtype=float)
    weights = np.array(initial_weights, dtype=float, copy=True)
    bias = float(initial_bias)

    mse_values = []
    n_samples = len(Y)

    for _ in range(epochs):
        Z = X @ weights + bias
        prediction = 1.0/(1.0+np.exp(-Z))
        ## perform mse to compute the loss.
        mse_values.append(round(float(np.mean((Y - prediction) ** 2)), 4))

        ## backwards compute
        error = Y-prediction

        dz = (2.0/n_samples)*(error)*prediction*(1-prediction)
        dw = X.T @ dz 

        db = np.sum(dz)

        ## update
        weights -= -learning_rate*dw
        bias -= -learning_rate*db

    ## use GD to update the initial_weights
    updated_weights=weights
    updated_bias = bias


    return updated_weights, updated_bias, mse_values