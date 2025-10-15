from time import time
from typing import TypeVar
from enum import Enum

class OverlayType(Enum):
    # Simulation speed
    SPEED = "speed"
    # Paused state
    PAUSED = "paused"
    MONSTER_PAUSED = "monster_paused"

class OverlayColor(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"

OVERLAY_TYPE_TO_X = {
    OverlayType.SPEED: 0.0,
    OverlayType.PAUSED: 30.0,
    OverlayType.MONSTER_PAUSED: 100.0,
}

class Overlay:
    def __init__(self, type: OverlayType, label: str, color: OverlayColor = OverlayColor.INFO, duration_ms: int | None = 1000):
        self.type = type
        self.label = label
        self.color = color
        self.duration_ms = duration_ms
        self.start_time = time() * 1000  # convert to milliseconds
    
    def is_expired(self) -> bool:
        '''
        Check if the overlay has expired based on its duration.

        Returns:
            bool: True if the overlay has expired, False otherwise.
        '''
        if self.duration_ms is None:
            return False
        current_time = time() * 1000  # convert to milliseconds
        return (current_time - self.start_time) > self.duration_ms
    
    def x(self) -> float:
        '''
        Get the x position of the overlay.

        Returns:
            float: The x position (always 10).
        '''

        return OVERLAY_TYPE_TO_X[self.type]
    

def cleanup_overlays(overlays: dict[OverlayType, Overlay]) -> dict[OverlayType, Overlay]:
    '''
    Remove inactive overlays from the dictionary.

    Args:
        overlays (dict[OverlayType, Overlay]): The current overlays.
    Returns:
        dict[OverlayType, Overlay]: The cleaned-up overlays.
    '''
    return {k: v for k, v in overlays.items() if not v.is_expired()}

def rm_overlay(overlays: dict[OverlayType, Overlay], overlay_type: OverlayType) -> dict[OverlayType, Overlay]:
    '''
    Remove a specific overlay from the dictionary.

    Args:
        overlays (dict[OverlayType, Overlay]): The current overlays.
        overlay_type (OverlayType): The type of overlay to remove.
    
    Returns:
        dict[OverlayType, Overlay]: The updated overlays.
    '''
    if overlay_type in overlays:
        del overlays[overlay_type]
    return overlays
