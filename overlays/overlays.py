from time import time
from typing import TypeVar
from enum import Enum

class OverlayType(Enum):
    # Simulation speed
    SPEED = "speed"

class OverlayColor(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Overlay:
    def __init__(self, name: str, color: OverlayColor = OverlayColor.INFO, duration_ms: int = 500):
        self.name = name
        self.color = color
        self.duration_ms = duration_ms
        self.start_time = time() * 1000  # convert to milliseconds
    
    def is_expired(self) -> bool:
        '''
        Check if the overlay has expired based on its duration.

        Returns:
            bool: True if the overlay has expired, False otherwise.
        '''
        current_time = time() * 1000  # convert to milliseconds
        return (current_time - self.start_time) > self.duration_ms
    

def cleanup_overlays(overlays: dict[OverlayType, Overlay]) -> dict[OverlayType, Overlay]:
    '''
    Remove inactive overlays from the dictionary.

    Args:
        overlays (dict[OverlayType, Overlay]): The current overlays.
    Returns:
        dict[OverlayType, Overlay]: The cleaned-up overlays.
    '''
    return {k: v for k, v in overlays.items() if not v.is_expired()}