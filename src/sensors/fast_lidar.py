import pybullet as p
import numpy as np


class Lidar:
    """Fast 2D lidar using preallocated ray buffers."""

    def __init__(self, 
                 body_id, 
                 num_beams=36, 
                 max_distance=25.0, 
                 fov=2*np.pi,
                 gui = False):

        self.body_id = body_id
        self.num_beams = num_beams
        self.max_distance = max_distance
        self.gui = gui
        self.debug_ids = None

        # Precompute beam angles
        self.angles = np.linspace(-fov/2, fov/2, num_beams)

        # Precompute unit directions
        self.directions = np.stack(
            [np.cos(self.angles), np.sin(self.angles)], axis=1
        )
        print(self.directions.shape)
        # Preallocate ray buffers
        self.ray_starts = np.zeros((num_beams, 3))
        self.ray_ends = np.zeros((num_beams, 3))

        # Distance output buffer
        self.distances = np.zeros(num_beams)

    def scan(self):
        """Perform lidar scan."""

        pos, orn = p.getBasePositionAndOrientation(self.body_id)
        yaw = p.getEulerFromQuaternion(orn)[2]

        cos_y = np.cos(yaw)
        sin_y = np.sin(yaw)

        # Rotate directions into world frame
        rot = np.array([[cos_y, -sin_y],
                        [sin_y,  cos_y]])

        world_dirs = self.directions @ rot.T

        # Ray start positions
        self.ray_starts[:, 0] = pos[0]
        self.ray_starts[:, 1] = pos[1]
        self.ray_starts[:, 2] = pos[2] + 0.2

        # Ray end positions
        self.ray_ends[:, 0] = pos[0] + world_dirs[:, 0] * self.max_distance
        self.ray_ends[:, 1] = pos[1] + world_dirs[:, 1] * self.max_distance
        self.ray_ends[:, 2] = pos[2] + 0.2

        results = p.rayTestBatch(self.ray_starts, self.ray_ends)

        for i, r in enumerate(results):
            self.distances[i] = r[2]  # hit_fraction
            
            # Update raycaster end position 
            self.ray_ends[i, 0] = pos[0] + world_dirs[i, 0] * self.max_distance * r[2]
            self.ray_ends[i, 1] = pos[1] + world_dirs[i, 1] * self.max_distance * r[2]
            
        if self.gui:
            if self.debug_ids is None:
                self.debug_ids = []
                for i in range(self.num_beams):
                    line_id = p.addUserDebugLine(
                        self.ray_starts[i],
                        self.ray_ends[i],
                        [1, 0, 0],
                        lifeTime=0
                    )
                    self.debug_ids.append(line_id)

            else:
                for i in range(self.num_beams):
                    p.addUserDebugLine(
                        self.ray_starts[i],
                        self.ray_ends[i],
                        [1, 0, 0],
                        replaceItemUniqueId=self.debug_ids[i]
                    )
            

        return self.distances  # already normalized