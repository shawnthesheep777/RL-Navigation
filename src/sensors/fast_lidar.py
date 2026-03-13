import pybullet as p
import numpy as np
import math


class Lidar:
    """Fast 2D lidar using preallocated ray buffers."""

    def __init__(self, 
                 body_id, 
                 goal_id,
                 num_beams=36, 
                 max_distance=1.0, 
                 fov=np.pi,
                 gui = False):

        self.body_id = body_id
        self.goal_body_id = goal_id
        self.num_beams = num_beams
        self.max_distance = max_distance
        self.gui = gui
        self.debug_ids = None

        # Precompute beam angles
        self.angles = np.linspace(0, 2*fov, num_beams, endpoint=False)

        # Precompute unit directions
        self.directions = np.stack(
            [np.cos(self.angles), np.sin(self.angles)], axis=1
        )

        # 70 100, 160 200, 250 290, 20 340 
        self.Left_degree = np.deg2rad([70,100])  
        self.Back_degree = np.deg2rad([160,200])
        self.Right_degree = np.deg2rad([250,290])
        self.Front_degree = np.deg2rad([20,340])

        # Create boolean masks for each direction
        Front_mask = (np.abs(self.angles) <= self.Front_degree[0]) | (np.abs(self.angles) >= self.Front_degree[1])
        Left_mask  = (np.abs(self.angles) >= self.Left_degree[0])  & (np.abs(self.angles) <= self.Left_degree[1])
        Back_mask  = (np.abs(self.angles) >= self.Back_degree[0])  & (np.abs(self.angles) <= self.Back_degree[1])
        Right_mask = (np.abs(self.angles) >= self.Right_degree[0]) & (np.abs(self.angles) <= self.Right_degree[1])

        # Get indices directly using np.where
        self.Front_index = np.sort(np.where(Front_mask)[0])
        self.Left_index  = np.sort(np.where(Left_mask)[0])
        self.Back_index  = np.sort(np.where(Back_mask)[0])
        self.Right_index = np.sort(np.where(Right_mask)[0])
        #print("self.Left_index ",self.Left_index )
        #print("self.Back_index", self.Back_index)
        #print("self.Front_index",self.Front_index)
        #print("self.Right_index",self.Right_index)

        # Combine all indices
        self.All_index = np.concatenate([self.Front_index, self.Left_index, self.Back_index, self.Right_index])
        #print(" self.All_index",self.All_index)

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
            
            # Update raycaster end position 
            self.ray_ends[i, 0] = pos[0] + world_dirs[i, 0] * self.max_distance * r[2]
            self.ray_ends[i, 1] = pos[1] + world_dirs[i, 1] * self.max_distance * r[2]
            
            # Update distance from body to object distance
            self.distances[i] = r[2]

        # Get the object IDs hit by rays in each direction
        front_hits = np.array([results[i][0] for i in self.Front_index])
        back_hits  = np.array([results[i][0] for i in self.Back_index])
        right_hits = np.array([results[i][0] for i in self.Right_index])
        left_hits  = np.array([results[i][0] for i in self.Left_index])

        # Filter rays that are within distance and NOT hitting goal
        self.Front_obstacle_index = self.Front_index[(self.distances[self.Front_index] <= 0.17) & (front_hits != self.goal_body_id)]
        self.Back_obstacle_index  = self.Back_index[(self.distances[self.Back_index] <= 0.17) & (back_hits  != self.goal_body_id)]
        self.Right_obstacle_index = self.Right_index[(self.distances[self.Right_index] <= 0.17) & (right_hits != self.goal_body_id)]
        self.Left_obstacle_index  = self.Left_index[(self.distances[self.Left_index] <= 0.17) & (left_hits  != self.goal_body_id)]

        # Combine all obstacle indices
        self.All_obstacle_index = np.concatenate([self.Front_obstacle_index,
                                                self.Back_obstacle_index,
                                                self.Right_obstacle_index,
                                                self.Left_obstacle_index])
        


        # Check if there is obstacle in each direction
        # FRONT
        if np.any(front_hits == self.goal_body_id):
            self.front_obstacle = False
        else:
            self.front_obstacle = np.any((self.distances[self.Front_index] <= 0.17))

        # BACK
        if np.any(back_hits == self.goal_body_id):
            self.back_obstacle = False
        else:
            self.back_obstacle = np.any((self.distances[self.Back_index] <= 0.17))

        # RIGHT
        if np.any(right_hits == self.goal_body_id):
            self.right_obstacle = False
        else:
            self.right_obstacle = np.any((self.distances[self.Right_index] <= 0.17))

        # LEFT
        if np.any(left_hits == self.goal_body_id):
            self.left_obstacle = False
        else:
            self.left_obstacle = np.any((self.distances[self.Left_index] <= 0.17))

        self.detect_obstacle = np.array([self.front_obstacle,self.back_obstacle,self.right_obstacle,self.left_obstacle])   
        
        self.obstacle_distances = {
            "Front_obstacle_distance": self.distances[self.Front_index],
            "Back_obstacle_distance" : self.distances[self.Back_index],
            "Right_obstacle_distance": self.distances[self.Right_index],
            "Left_obstacle_distance" : self.distances[self.Left_index],
        }
        
   
        
        if self.gui:
            if self.debug_ids is None:
                self.debug_ids = []
                for i in range(self.num_beams):
                    if i in self.All_obstacle_index :
                        line_id = p.addUserDebugLine(
                            self.ray_starts[i],
                            self.ray_ends[i],
                            [1, 0, 0],
                            lifeTime=0
                        )
                    else:
                          line_id = p.addUserDebugLine(
                            self.ray_starts[i],
                            self.ray_ends[i],
                            [1, 1, 1],
                            lifeTime=0
                        )
                    self.debug_ids.append(line_id)

            else:
                for i in range(self.num_beams):
                    if i in self.All_obstacle_index :
                        p.addUserDebugLine(
                            self.ray_starts[i],
                            self.ray_ends[i],
                            [1, 0, 0],
                            replaceItemUniqueId=self.debug_ids[i]
                        )
                    else:
                        p.addUserDebugLine(
                            self.ray_starts[i],
                            self.ray_ends[i],
                            [1, 1, 1],
                            replaceItemUniqueId=self.debug_ids[i]
                        )
            

        return self.distances, self.detect_obstacle, self.obstacle_distances  # already normalized