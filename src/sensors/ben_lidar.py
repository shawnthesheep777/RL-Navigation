import pybullet as p
import numpy as np


class Lidar:
    """Simple 2D lidar sensor using PyBullet raycasts."""

    def __init__(self, body_id,
                 num_beams=36,
                 max_distance=25.0,
                 fov=2*np.pi,
                 gui = False):

        self.body_id = body_id
        self.num_beams = num_beams
        self.max_distance = max_distance
        self.fov = fov
        self.gui = gui

        self.angles = np.linspace(-fov/2, fov/2, num_beams)

    def scan(self):
        """Return lidar distance readings."""

        pos, orn = p.getBasePositionAndOrientation(self.body_id)
        yaw = p.getEulerFromQuaternion(orn)[2]

        ray_starts = []
        ray_ends = []

        for a in self.angles:
            angle = yaw + a

            start = [pos[0], pos[1], pos[2] + 0.2]

            end = [
                pos[0] + self.max_distance*np.cos(angle),
                pos[1] + self.max_distance*np.sin(angle),
                pos[2] + 0.2
            ]

            ray_starts.append(start)
            ray_ends.append(end)
            
            if (self.gui):
                p.addUserDebugLine(start, end, [1,0,0], lifeTime=0)

        results = p.rayTestBatch(ray_starts, ray_ends)

        distances = []

        for r in results:
            hit_fraction = r[2]
            dist = hit_fraction * self.max_distance
            distances.append(dist)

        return np.array(distances) / self.max_distance