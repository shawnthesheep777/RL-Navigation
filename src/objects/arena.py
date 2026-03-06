import pybullet as p
import numpy as np
import pandas as pd


class Arena:
    """Arena with bounding walls and randomly placed internal walls."""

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
        self.wall_segments = []

        self.goal_id = None
        self.goal_pose = None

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
            body_id = self._create_wall_segment(start_pos, end_pos, bounding=True)
            self.walls.append(body_id)

    def _create_random_walls(self, num_walls):
        """Generate random internal walls.

        Args:
            num_walls: # of walls
        """
        half_size = self.world_size / 2
        spawn_safe_zone = 1.25
        margin = 0.5
        placed_segments = []

        def _point_segment_distance(point, seg_start, seg_end):
            seg_vec = seg_end - seg_start
            seg_len_sq = np.dot(seg_vec, seg_vec)
            if seg_len_sq == 0:
                return np.linalg.norm(point - seg_start)
            t = np.dot(point - seg_start, seg_vec) / seg_len_sq
            t = np.clip(t, 0.0, 1.0)
            projection = seg_start + t * seg_vec
            return np.linalg.norm(point - projection)

        def _segment_distance(seg_a, seg_b):
            a_start, a_end = seg_a
            b_start, b_end = seg_b
            a_vec = a_end - a_start
            b_vec = b_end - b_start
            r = a_start - b_start
            a_len_sq = np.dot(a_vec, a_vec)
            b_len_sq = np.dot(b_vec, b_vec)
            if a_len_sq == 0 and b_len_sq == 0:
                return np.linalg.norm(a_start - b_start)
            if a_len_sq == 0:
                return _point_segment_distance(a_start, b_start, b_end)
            if b_len_sq == 0:
                return _point_segment_distance(b_start, a_start, a_end)

            cross = a_vec[0] * b_vec[1] - a_vec[1] * b_vec[0]
            if cross != 0:
                t = (r[0] * b_vec[1] - r[1] * b_vec[0]) / cross
                u = (r[0] * a_vec[1] - r[1] * a_vec[0]) / cross
                if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                    return 0.0

            return min(
                _point_segment_distance(a_start, b_start, b_end),
                _point_segment_distance(a_end, b_start, b_end),
                _point_segment_distance(b_start, a_start, a_end),
                _point_segment_distance(b_end, a_start, a_end),
            )

        def _rect_corners(seg_start, seg_end, thickness):
            delta = seg_end - seg_start
            length = np.linalg.norm(delta)
            if length == 0:
                direction = np.array([1.0, 0.0])
            else:
                direction = delta / length
            normal = np.array([-direction[1], direction[0]])
            half_length = length / 2
            half_thickness = thickness / 2
            center = (seg_start + seg_end) / 2
            return np.array(
                [
                    center + direction * half_length + normal * half_thickness,
                    center + direction * half_length - normal * half_thickness,
                    center - direction * half_length - normal * half_thickness,
                    center - direction * half_length + normal * half_thickness,
                ]
            )

        def _rects_overlap(corners_a, corners_b):
            axes = []
            for corners in (corners_a, corners_b):
                edge1 = corners[1] - corners[0]
                edge2 = corners[3] - corners[0]
                for edge in (edge1, edge2):
                    normal = np.array([-edge[1], edge[0]])
                    normal_len = np.linalg.norm(normal)
                    if normal_len == 0:
                        continue
                    axes.append(normal / normal_len)

            for axis in axes:
                proj_a = np.dot(corners_a, axis)
                proj_b = np.dot(corners_b, axis)
                if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                    return False
            return True

        def _segments_too_close(seg_a, seg_b, min_clearance):
            a_start, a_end = seg_a
            b_start, b_end = seg_b
            rect_a = _rect_corners(a_start, a_end, self.wall_thickness)
            rect_b = _rect_corners(b_start, b_end, self.wall_thickness)
            if _rects_overlap(rect_a, rect_b):
                return True
            return _segment_distance(seg_a, seg_b) <= min_clearance

        for _ in range(num_walls):
            max_attempts = 1000
            found = False
            start = None
            end = None
            start_np = None
            end_np = None
            for _ in range(max_attempts):
                x = np.random.uniform(-half_size + margin + 2, half_size - margin - 2)
                y = np.random.uniform(-half_size + margin + 2, half_size - margin - 2)
                if np.abs(x) <= spawn_safe_zone and np.abs(y) <= spawn_safe_zone:
                    continue

                length = np.random.uniform(2, 5)
                angle_choices = np.deg2rad([0, 45, 90, 130])
                angle = np.random.choice(angle_choices)

                dx = (length / 2) * np.cos(angle)
                dy = (length / 2) * np.sin(angle)

                start = [x - dx, y - dy]
                end = [x + dx, y + dy]
                start_np = np.array(start)
                end_np = np.array(end)

                xmin = min(start[0], end[0])
                xmax = max(start[0], end[0])
                ymin = min(start[1], end[1])
                ymax = max(start[1], end[1])

                safe = spawn_safe_zone

                intersects_safe_square = (
                    xmax >= -safe and xmin <= safe and ymax >= -safe and ymin <= safe
                )

                if intersects_safe_square:
                    continue

                # Check both endpoints are inside arena
                if (
                    np.abs(start[0]) < half_size - margin
                    and np.abs(start[1]) < half_size - margin
                    and np.abs(end[0]) < half_size - margin
                    and np.abs(end[1]) < half_size - margin
                ):
                    min_clearance = self.wall_thickness
                    overlaps_existing = any(
                        _segments_too_close((start_np, end_np), seg, min_clearance)
                        for seg in placed_segments
                    )
                    if overlaps_existing:
                        continue
                    found = True
                    break

            if found:
                body_id = self._create_wall_segment(start, end, False)
                self.walls.append(body_id)
                placed_segments.append((start_np, end_np))

    def _create_wall_segment(self, start_pos, end_pos, bounding):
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

        self.wall_segments.append(
            {
                "wall_id": body_id,
                "bounding": bounding,
                "start_x": float(start_np[0]),
                "start_y": float(start_np[1]),
                "end_x": float(end_np[0]),
                "end_y": float(end_np[1]),
                "length": float(length),
                "thickness": float(self.wall_thickness),
                "height": float(self.wall_height),
                "angle_rad": float(angle),
            }
        )

        return body_id

    def check_collision(self, body_id):
        """Check if a body is colliding with any wall.

        Args:
            body_id: another object's reference.
        """
        for wall_id in self.walls:
            contact_points = p.getContactPoints(body_id, wall_id)
            if contact_points:
                return True

        return False

    def remove_walls(self):
        """Remove all walls from simulation."""
        for body_id in self.walls:
            p.removeBody(body_id)
        self.walls.clear()

    def export_obstacles(self) -> None:
        """Exports wall data to csv."""
        columns = [
            "wall_id",
            "bounding",
            "start_x",
            "start_y",
            "end_x",
            "end_y",
            "length",
            "thickness",
            "height",
            "angle_rad",
        ]
        df = pd.DataFrame(self.wall_segments)
        df = df.reindex(columns=columns)
        df.to_csv("obstacles.csv", index=False)
        print("Successfully saved walls")


    def spawn_goal_car(
        self,
        urdf_path,
        max_attempts=200,
        spawn_safe_zone=1.25,
        margin=1.0,
        z=0.01,
    ):
        """Spawn a static goal car that does not overlap walls.

        Args:
            urdf_path: path to the car URDF
            max_attempts: maximum number of placement attempts
            spawn_safe_zone: avoid spawning near the center start area
            margin: keep away from arena boundary walls
            z: base height for URDF spawn
        """
        half_size = self.world_size / 2

        if self.goal_id is not None:
            p.removeBody(self.goal_id)
            self.goal_id = None
            self.goal_pose = None

        for _ in range(max_attempts):
            x = np.random.uniform(-half_size + margin, half_size - margin)
            y = np.random.uniform(-half_size + margin, half_size - margin)
            yaw = np.random.uniform(-np.pi, np.pi)

            # keep center spawn area free
            if np.abs(x) <= spawn_safe_zone and np.abs(y) <= spawn_safe_zone:
                continue

            orientation = p.getQuaternionFromEuler([0, 0, yaw])

            goal_id = p.loadURDF(
                urdf_path,
                basePosition=[x, y, z],
                baseOrientation=orientation,
                useFixedBase=True,
            )

            # --- Color goal car ---
            try:
                # 1) Color chassis (base link) red
                p.changeVisualShape(goal_id, -1, rgbaColor=[1, 0, 0, 1])

                # 2) Color wheels black (detect by joint/link name)
                num_joints = p.getNumJoints(goal_id)
                for j in range(num_joints):
                    joint_info = p.getJointInfo(goal_id, j)
                    link_name = joint_info[12].decode("utf-8").lower()

                    if "wheel" in link_name:
                        p.changeVisualShape(goal_id, j, rgbaColor=[0, 0, 0, 1])
                    else:
                        # Other parts same red as body
                        p.changeVisualShape(goal_id, j, rgbaColor=[1, 0, 0, 1])

            except Exception as e:
                print("Coloring failed:", e)
                # let physics register contacts
                p.stepSimulation()

            collides = False
            for wall_id in self.walls:
                if p.getContactPoints(goal_id, wall_id):
                    collides = True
                    break

            if collides:
                p.removeBody(goal_id)
                continue

            self.goal_id = goal_id
            self.goal_pose = (x, y, yaw)
            print(f"Goal spawned at x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}")
            return goal_id

        raise RuntimeError("Failed to place goal car without colliding with walls.")
    
    def remove_goal(self):
        """Remove goal car from simulation."""
        if self.goal_id is not None:
            p.removeBody(self.goal_id)
            self.goal_id = None
            self.goal_pose = None

    def get_goal_position(self):
        pos, _ = p.getBasePositionAndOrientation(self.goal_id)
        return np.array([pos[0], pos[1]], dtype=np.float32)
    