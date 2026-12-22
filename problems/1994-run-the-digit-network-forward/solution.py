import numpy as np


def digit_network_forward(image, weights, biases):
    """Run an image through a fully connected sigmoid network.

    Returns (output activations rounded to 4 decimals, predicted digit).
    """
    layer_in = np.array(image)
    # biases = np.array(biases)
    # weights = np.array(weights)

    layer_in = layer_in.flatten()

    ## multiply the weights
    for w_l, b_l in zip(weights,biases):
        w_l = np.array(w_l)
        b_l = np.array(b_l)
        layer_o = w_l @ layer_in
        layer_o = layer_o + b_l
        sig = 1/(1+np.exp(-layer_o))
        layer_in = sig
    ## save the last layer and find the highest probability
    output_activations = np.round(layer_in, 4).tolist()
    predicted_digit = int(np.argmax(layer_in))

    return (output_activations, predicted_digit)