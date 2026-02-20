import pybullet as p
import numpy as np
import math 

class Lidar():

    def __init__(self,object,lidar_position):

        #Object to mount lidar sensor
        self.object = object 

        # Position and Quaternion of the object
        self.object_position = 0
        self.object_quat = 0

        # Quaternion of the Lidar Sensor 
        self.start_quat  = [0,0,0,1]
        
        #Lidar position in body frame
        self.lidar_position = lidar_position

        #Lidar Point distance 
        self.end_point = 1

        #Lidar Start Position
        self.start_position = 0 

        #Number of laser point 
        self.angle_number = 10

         #Lidar End Position
        self.end_position = np.zeros((self.angle_number,3))

        #Angle
        self.angle_plus = math.radians(360 / self.angle_number)
        self.angle = self.angle_plus 

        #life time of the ray
        self.lifetime = 0.02

    def update_position(self):
        #Getting object location and 1uaterinion in world frame 
        self.object_position, self.object_quat = p.getBasePositionAndOrientation(self.object)
        
    def ray_activate(self):
        
        #Reset the Angle 
        self.angle = 0

        #Register new end_position
        for i in range(self.angle_number):
            
            #Update to the latest position 
            self.update_position()

            local_end = [self.end_point * math.cos(self.angle), self.end_point * math.sin(self.angle), 0.2]

            self.end_position[i] , _ = p.multiplyTransforms(self.object_position,self.object_quat,local_end,self.start_quat)
            world_start, _ = p.multiplyTransforms(self.object_position, self.object_quat,self.lidar_position,self.start_quat)

            p.addUserDebugLine(world_start , self.end_position[i][:], [0, 0, 0], lineWidth=1, lifeTime=self.lifetime)

            self.angle += self.angle_plus
        
  




        
        


        



    