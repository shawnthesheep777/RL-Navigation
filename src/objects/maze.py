import pybullet as p
import numpy as np


class Maze:
    """Maze with bounding walls and randomly placed internal walls."""

    def __init__(
        self,
        sim,
        world_size=25,
        wall_height=1,
        wall_thickness=0.2,
        num_random_walls=15,
        seed=None,
    ):
        self.sim = sim
        self.world_size = world_size
        self.wall_height = wall_height
        self.wall_thickness = wall_thickness
        self.walls = []

        if seed is not None:
            np.random.seed(seed)

        self._create_bounding_walls()
        self._create_random_walls(num_random_walls)

    def _create_bounding_walls(self):
        """Create 4 walls around the arena perimeter."""
        half_size = self.world_size / 2

        walls_data = [
            ([-half_size, half_size], [half_size, half_size]),
            ([-half_size, -half_size], [half_size, -half_size]),
            ([half_size, -half_size], [half_size, half_size]),
            ([-half_size, -half_size], [-half_size, half_size]),
        ]

        for start_pos, end_pos in walls_data:
            body_id = self._create_wall_segment(start_pos, end_pos)
            self.walls.append(body_id)

    def _create_random_walls(self, num_walls):
        """Generate random internal walls.
        
        Args:
            num_walls: # of walls
        """
        half_size = self.world_size / 2
        spawn_safe_zone = 3.0
        margin = 0.5

        for _ in range(num_walls):
            while True:
                x = np.random.uniform(-half_size + margin + 2, half_size - margin - 2)
                y = np.random.uniform(-half_size + margin + 2, half_size - margin - 2)
                if np.abs(x) <= spawn_safe_zone and np.abs(y) <= spawn_safe_zone:
                    continue
                
                length = np.random.uniform(3, 20)
                angle = np.deg2rad(np.random.choice([0, 90]))

                dx = (length / 2) * np.cos(angle)
                dy = (length / 2) * np.sin(angle)

                start = [x - dx, y - dy]
                end = [x + dx, y + dy]

                xmin = min(start[0], end[0])
                xmax = max(start[0], end[0])
                ymin = min(start[1], end[1])
                ymax = max(start[1], end[1])

                safe = spawn_safe_zone

                intersects_safe_square = (xmax >= -safe and xmin <= safe and
                                        ymax >= -safe and ymin <= safe)

                if intersects_safe_square:
                    continue
                
                # Check both endpoints are inside arena
                if (np.abs(start[0]) < half_size - margin and 
                    np.abs(start[1]) < half_size - margin and
                    np.abs(end[0]) < half_size - margin and 
                    np.abs(end[1]) < half_size - margin):
                    break

            body_id = self._create_wall_segment(start, end)
            self.walls.append(body_id)

    def _create_wall_segment(self, start_pos, end_pos):
        """Create a single wall segment.
        
        Args:
            start_pos: starting position of the wall
            end_pos: ending position of the wall
        """
        start_np = np.array(start_pos)
        end_np = np.array(end_pos)
        delta = end_np - start_np
        length = np.linalg.norm(delta)

        center_xy = (start_np + end_np) / 2
        center_z = self.wall_height / 2

        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[length / 2, self.wall_thickness / 2, self.wall_height / 2],
        )

        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[length / 2, self.wall_thickness / 2, self.wall_height / 2],
            rgbaColor=[0.3, 0.3, 0.3, 1],
        )

        angle = np.arctan2(delta[1], delta[0])
        orientation = p.getQuaternionFromEuler([0, 0, angle])

        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[center_xy[0], center_xy[1], center_z],
            baseOrientation=orientation,
        )

        return body_id

    def check_collision(self, body_id):
        """Check if a body is colliding with any wall.
        
        Args:
            body_id: another object's reference.
        """
        for body_id in self.walls:
            contact_points = p.getContactPoints(body_id, body_id)
            if contact_points:
                return True
        return False

    def remove_all(self):
        """Remove all walls from simulation."""
        for body_id in self.walls:
            p.removeBody(body_id)
        self.walls.clear()