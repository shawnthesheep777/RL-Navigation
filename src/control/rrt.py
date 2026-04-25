import math

import numpy as np
import pybullet as p


class RRTEvasionController:
    """RRT-based controller that drives a target car away from a seeker."""

    def __init__(
        self,
        target_car,
        seeker_car,
        arena,
        steer_max,
        throttle_max,
        rng=None,
        replan_interval=20,
        max_nodes=140,
        step_size=1.2,
        waypoint_tolerance=0.8,
        clearance=0.7,
        goal_sample_rate=0.2,
    ):
        # The target car is controlled here; the seeker is still controlled by
        # the RL policy through the environment action.
        self.target_car = target_car
        self.seeker_car = seeker_car
        self.arena = arena
        self.steer_max = steer_max
        self.throttle_max = throttle_max
        self.rng = rng if rng is not None else np.random.default_rng()
        self.replan_interval = replan_interval
        self.max_nodes = max_nodes
        self.step_size = step_size
        self.waypoint_tolerance = waypoint_tolerance
        self.clearance = clearance
        self.goal_sample_rate = goal_sample_rate

        # plan stores XY waypoints. It is rebuilt periodically so the target can
        # react when the seeker changes direction.
        self.plan = []
        self.steps_since_replan = replan_interval

    def reset(self):
        self.plan = []
        self.steps_since_replan = self.replan_interval

    def control(self):
        target_xy, target_yaw = self._pose_xy_yaw(self.target_car.body_id)
        seeker_xy, _ = self._pose_xy_yaw(self.seeker_car.body_id)

        if not self._point_is_free(target_xy):
            self.plan = []
            self._stop_target()
            return 0.0, 0.0

        # Replan from the target's current location, not from the old waypoint,
        # because physics may drift the car away from the previous planned path.
        if self._needs_replan(target_xy):
            self.plan = self._plan_path(target_xy, seeker_xy)
            self.steps_since_replan = 0

        # Track only the first waypoint in the path. The controller will pop
        # reached waypoints and replan soon if the path becomes stale.
        waypoint = self._next_waypoint(target_xy, seeker_xy)
        steer, throttle = self._track_waypoint(target_xy, target_yaw, waypoint)

        if throttle == 0.0:
            self._stop_target()

        self.target_car.set_steering(steer)
        self.target_car.set_throttle(throttle, steer)
        self.steps_since_replan += 1

        return steer, throttle

    def _needs_replan(self, target_xy):
        # Replan on a timer, when no path exists, or when the target has nearly
        # reached the end of the current path.
        if self.steps_since_replan >= self.replan_interval:
            return True
        if not self.plan:
            return True
        return np.linalg.norm(self.plan[-1] - target_xy) < self.waypoint_tolerance

    def _next_waypoint(self, target_xy, seeker_xy):
        # Remove waypoints that are already close enough to the current car pose.
        while self.plan and np.linalg.norm(self.plan[0] - target_xy) < self.waypoint_tolerance:
            self.plan.pop(0)

        if self.plan and self._segment_is_free(target_xy, self.plan[0]):
            return self.plan[0]
        if self.plan:
            # The car may have drifted away from the last planned edge. Drop the
            # stale path instead of tracking a waypoint through a wall.
            self.plan = []

        return self._fallback_waypoint(target_xy, seeker_xy)

    def _fallback_waypoint(self, target_xy, seeker_xy):
        # If RRT cannot find a useful path, try short safe moves generally away
        # from the seeker. Never return a waypoint whose point or edge is not
        # collision-free; otherwise fallback can drive the target into a wall.
        direction = target_xy - seeker_xy
        direction_norm = np.linalg.norm(direction)
        if direction_norm < 1e-6:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / direction_norm

        base_angle = math.atan2(direction[1], direction[0])
        angle_offsets = np.deg2rad([0, -30, 30, -60, 60, -90, 90, 135, -135, 180])
        distance_scales = [1.0, 0.75, 0.5, 0.25]

        best_waypoint = None
        best_score = -float("inf")
        for scale in distance_scales:
            distance = self.step_size * scale
            for offset in angle_offsets:
                angle = base_angle + offset
                candidate = target_xy + np.array([math.cos(angle), math.sin(angle)]) * distance
                candidate = self._clamp_to_arena(candidate)
                if not self._point_is_free(candidate):
                    continue
                if not self._segment_is_free(target_xy, candidate):
                    continue

                score = self._evasion_score(candidate, seeker_xy)
                if score > best_score:
                    best_score = score
                    best_waypoint = candidate

        if best_waypoint is None:
            return np.array(target_xy, dtype=float)
        return best_waypoint

    def _plan_path(self, start_xy, seeker_xy):
        if not self._point_is_free(start_xy):
            return []

        # Standard RRT bookkeeping: nodes are XY points and parents reconstruct
        # the path after the best evasive node is selected.
        nodes = [np.array(start_xy, dtype=float)]
        parents = [-1]
        best_idx = 0
        best_score = self._evasion_score(nodes[0], seeker_xy)

        for _ in range(self.max_nodes):
            sample = self._sample_point(start_xy, seeker_xy)
            nearest_idx = self._nearest_node(nodes, sample)
            new_xy = self._steer_toward(nodes[nearest_idx], sample)

            # Reject nodes and edges that would put the target too close to an
            # internal wall or outside the arena boundary.
            if not self._point_is_free(new_xy):
                continue
            if not self._segment_is_free(nodes[nearest_idx], new_xy):
                continue

            nodes.append(new_xy)
            parents.append(nearest_idx)

            # This is an evasion planner, so the "goal" is the valid sampled
            # node with the best distance-from-seeker score.
            score = self._evasion_score(new_xy, seeker_xy)
            if score > best_score:
                best_score = score
                best_idx = len(nodes) - 1

        return self._trace_path(nodes, parents, best_idx)

    def _sample_point(self, start_xy, seeker_xy):
        # Bias some samples in the direction opposite the seeker. The remaining
        # samples are uniform so the tree can still route around walls.
        if self.rng.random() < self.goal_sample_rate:
            away = start_xy - seeker_xy
            away_norm = np.linalg.norm(away)
            if away_norm < 1e-6:
                angle = self.rng.uniform(-math.pi, math.pi)
                away = np.array([math.cos(angle), math.sin(angle)])
            else:
                away = away / away_norm
            return self._clamp_to_arena(start_xy + away * self.step_size * 4.0)

        half_size = self.arena.world_size / 2 - self.clearance
        return self.rng.uniform(-half_size, half_size, size=2)

    def _nearest_node(self, nodes, sample):
        distances = [np.linalg.norm(node - sample) for node in nodes]
        return int(np.argmin(distances))

    def _steer_toward(self, start, sample):
        delta = sample - start
        dist = np.linalg.norm(delta)
        if dist <= self.step_size:
            return sample
        return start + delta / dist * self.step_size

    def _trace_path(self, nodes, parents, idx):
        path = []
        while idx != -1:
            path.append(nodes[idx])
            idx = parents[idx]
        path.reverse()
        # The first node is the target's current position, so it is not a
        # waypoint the controller should drive toward.
        return path[1:]

    def _track_waypoint(self, target_xy, target_yaw, waypoint):
        delta = waypoint - target_xy
        distance = np.linalg.norm(delta)
        if distance < 1e-6 or not self._segment_is_free(target_xy, waypoint):
            return 0.0, 0.0

        desired_yaw = math.atan2(delta[1], delta[0])
        heading_error = self._wrap_angle(desired_yaw - target_yaw)

        steer = np.clip(heading_error, -self.steer_max, self.steer_max)
        # Slow down when the waypoint is behind the car. This avoids commanding
        # full throttle while the target still needs to turn.
        alignment = max(0.25, math.cos(heading_error))
        speed_scale = np.clip(distance / self.step_size, 0.3, 1.0)
        throttle = self.throttle_max * 0.65 * alignment * speed_scale

        return float(steer), float(throttle)

    def _evasion_score(self, xy, seeker_xy):
        # Prefer nodes farther from the seeker, but slightly penalize wall-hugging
        # and drifting all the way to arena edges.
        seeker_dist = np.linalg.norm(xy - seeker_xy)
        wall_penalty = self._nearest_wall_penalty(xy)
        center_penalty = 0.03 * np.linalg.norm(xy)
        return seeker_dist - wall_penalty - center_penalty

    def _nearest_wall_penalty(self, xy):
        min_dist = float("inf")
        for seg in self.arena.wall_segments:
            start = np.array([seg["start_x"], seg["start_y"]])
            end = np.array([seg["end_x"], seg["end_y"]])
            min_dist = min(min_dist, self._point_segment_distance(xy, start, end))

        if min_dist == float("inf"):
            return 0.0
        return max(0.0, self.clearance * 2.0 - min_dist) * 2.0

    def _point_is_free(self, xy):
        # Keep a clearance buffer so the car body does not clip walls even though
        # the planner only reasons about the car's XY center point.
        half_size = self.arena.world_size / 2 - self.clearance
        if abs(xy[0]) > half_size or abs(xy[1]) > half_size:
            return False

        for seg in self.arena.wall_segments:
            if seg["bounding"]:
                continue
            start = np.array([seg["start_x"], seg["start_y"]])
            end = np.array([seg["end_x"], seg["end_y"]])
            wall_clearance = self.clearance + seg["thickness"] / 2
            if self._point_segment_distance(xy, start, end) < wall_clearance:
                return False

        return True

    def _segment_is_free(self, start, end):
        # Collision check an edge by sampling points along it. This is simpler
        # than exact rectangle intersection and works well for short RRT edges.
        distance = np.linalg.norm(end - start)
        checks = max(2, int(math.ceil(distance / (self.clearance * 0.5))))
        for i in range(checks + 1):
            point = start + (end - start) * (i / checks)
            if not self._point_is_free(point):
                return False
        return True

    def _clamp_to_arena(self, xy):
        half_size = self.arena.world_size / 2 - self.clearance
        return np.clip(xy, -half_size, half_size)

    def _pose_xy_yaw(self, body_id):
        pos, orn = p.getBasePositionAndOrientation(body_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return np.array(pos[:2], dtype=float), yaw

    def _stop_target(self):
        self.target_car.set_steering(0.0)
        self.target_car.set_throttle(0.0, 0.0)
        p.resetBaseVelocity(
            self.target_car.body_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0],
        )

    def _point_segment_distance(self, point, seg_start, seg_end):
        seg_vec = seg_end - seg_start
        seg_len_sq = np.dot(seg_vec, seg_vec)
        if seg_len_sq == 0:
            return np.linalg.norm(point - seg_start)

        t = np.dot(point - seg_start, seg_vec) / seg_len_sq
        t = np.clip(t, 0.0, 1.0)
        projection = seg_start + t * seg_vec
        return np.linalg.norm(point - projection)

    def _wrap_angle(self, angle):
        return math.atan2(math.sin(angle), math.cos(angle))
