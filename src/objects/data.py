import numpy as np
import pybullet as p

class DataCollector():

    def __init__(self, car):
        self.car = car
    
    def get_car_state(self):
        """Get car state.
        
        Returns:
            np list of car's physical states
        """
        position, quaternion = p.getBasePositionAndOrientation(self.car.body_id)
        velocity, angular_velocity = p.getBaseVelocity(self.car.body_id)
        
        v_x, v_y, v_z = velocity
        w_x, w_y, w_z = angular_velocity
        pos_x, pos_y, pos_z = position
        roll, pitch, yaw = p.getEulerFromQuaternion(quaternion)
        
        speed_mps = np.sqrt(np.square(v_x) + np.square(v_y))

        return np.array([
            pos_x,
            pos_y, 
            yaw,
            speed_mps,
            w_z
        ])