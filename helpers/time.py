DEFAULT_TIMEOUT = 0.05
MIN_SPEED_MULTIPLIER = 0.1
MAX_SPEED_MULTIPLIER = 5.0

def get_timeout(multiplier: float) -> float:
    '''
    Get the speed for rendering based on a multiplier.
    
    Args:
        multiplier (float): The multiplier to adjust the default speed.

    Returns:
        float: The adjusted speed for rendering.

    Example:
        >>> get_timeout(2.0)
        0.025
        >>> get_timeout(0.5)
        0.1
    '''
    return DEFAULT_TIMEOUT / multiplier


def change_speed(multiplier: float, delta: float = 0.1) -> float:
    '''
    Change the speed multiplier by a given delta, ensuring it stays within bounds.

    Args:
        multiplier (float): The current speed multiplier.
        delta (float): The amount to change the multiplier by. Default is 0.1.
    
    Returns:
        float: The new speed multiplier, constrained between 0.1 and 5.0.
    '''
    new_multiplier = multiplier + delta
    return max(MIN_SPEED_MULTIPLIER, min(MAX_SPEED_MULTIPLIER, new_multiplier))