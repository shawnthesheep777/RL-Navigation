import pybullet as p 

class Controller:

    def __init__(self,object,steer_max,throttle_max):
        self.increase_rate_control = 0.015
        self.decrease_rate_control = 0.015
        self.threshold = 0.001
        self.init_steer = 0
        self.init_throttle = 0

        self.steer_max = steer_max
        self.throttle_max = throttle_max

        self.object = object

    def control_keyboard(self):

        keys = p.getKeyboardEvents()

        # Steer
        # The steer angle will be gradually increased and decreased according to the increase_rate_control 
        if keys.get(ord("a"), 0) & p.KEY_IS_DOWN:
            self.init_steer += (self.steer_max - self.init_steer) * self.increase_rate_control
        if keys.get(ord("d"), 0) & p.KEY_IS_DOWN:
            self.init_steer += (-self.steer_max - self.init_steer) * self.increase_rate_control
        # If no input of a and d, the angle will gradaully decrease and set to zero under threshold 
        if not keys.get(ord("a"), 0) and not keys.get(ord("d"), 0) and abs(self.init_steer) < self.threshold:  # changed these to abs bc there was a negative error that made it only work turning one side
            self.init_steer = 0
        else:
            self.init_steer  -=  self.init_steer * self.decrease_rate_control

        # Throttle 
        # The Speed will be gradually increased and decreased according to the increase_rate_control 
        if keys.get(ord("w"), 0) & p.KEY_IS_DOWN:
            self.init_throttle += (self.throttle_max  - self.init_throttle) * self.increase_rate_control
        if keys.get(ord("s"), 0) & p.KEY_IS_DOWN:
            self.init_throttle += (-self.throttle_max  - self.init_throttle) * self.increase_rate_control
        # If no input of w and s, the throttle will gradaully decrease and set to zero under threshold 
        if not keys.get(ord("w"), 0) and not keys.get(ord("s"), 0) and abs(self.init_throttle) < self.threshold:
            self.init_throttle = 0
        else:
            self.init_throttle  -=  self.init_throttle * self.decrease_rate_control
            
        ######## Debugging Purpose########
        '''
        print("============================")
        print("throttle", self.init_throttle)
        print("steer", self.init_steer)
        '''

        self.object .set_steering(self.init_steer)
        self.object .set_throttle(self.init_throttle, self.init_steer)
