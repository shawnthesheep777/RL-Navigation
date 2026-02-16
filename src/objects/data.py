import pandas as pd
import numpy as np
import pybullet as p

class CarDataCollector():
    """Data colelctor for the car."""
    def __init__(self, car):
        self.data = []
        self.car = car

    def save_car_state(self) -> None:
        """Saves current car state to data."""
        position, quaternion = p.getBasePositionAndOrientation(self.car.body_id)
        velocity, angular_velocity = p.getBaseVelocity(self.car.body_id)
        
        v_x, v_y, v_z = velocity
        w_x, w_y, w_z = angular_velocity
        pos_x, pos_y, pos_z = position
        roll, pitch, yaw = p.getEulerFromQuaternion(quaternion)
        speed_mps = np.sqrt(np.square(v_x) + np.square(v_y))

        payload = np.array([
            pos_x,
            pos_y, 
            yaw,
            speed_mps,
            w_z
        ])

        self.filter_small_values(payload)
        self.data.append(payload)

    def filter_small_values(self, payload, epsilon=1e-6) -> None:
        """Sets small values to 0.
        
        Args:
            payload: np array containing data values.
        """
        mask = np.abs(payload) < epsilon
        payload[mask] = 0.0
    
    def export(self) -> None:
        """Exports data to csv."""
        df = pd.DataFrame(
            self.data, columns=[
                'position_x', 
                'position_y', 
                'yaw', 
                'speed_mps', 
                'angular_velocity_z'
            ])
        df.to_csv('car_data.csv', index=False)
        print('Successfully saved data')