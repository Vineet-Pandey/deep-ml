import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    # Your code here
    l2_norm  = np.linalg.norm(gradient)
    if l2_norm !=0:
        direction = gradient/l2_norm
        descent_direction = -direction
    else:
        direction = np.zeros_like(gradient)
        descent_direction = np.zeros_like(gradient)


    return {"magnitude": l2_norm, "direction": direction, "descent_direction": descent_direction}