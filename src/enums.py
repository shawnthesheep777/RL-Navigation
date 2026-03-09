from enum import Enum

class Termination(Enum):
    NONE = 0
    GOAL_REACHED = 1
    COLLISION = 2
    TIME_LIMIT = 3