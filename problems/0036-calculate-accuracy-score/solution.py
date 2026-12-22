import numpy as np

def accuracy_score(y_true, y_pred):
    # Your code here
    m, = y_true.shape

    output = np.mean(y_true==y_pred)

    return output