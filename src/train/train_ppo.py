
# to visualize training stats in real time, run: tensorboard --logdir ./ppo_car_tensorboard/

import gymnasium as gym
import numpy as np
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)

from src.envs.env1 import CarEnv


class SuccessRateCallback(BaseCallback):
    def __init__(self, window_size=100, verbose=0):
        super().__init__(verbose)
        self.success_window = deque(maxlen=window_size)
        self.metric_name = f"train/success_rate_{window_size}"

    def _on_step(self):
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return True

        for done, info in zip(dones, infos):
            if done:
                self.success_window.append(float(info.get("is_success", False)))

        if self.success_window:
            self.logger.record(self.metric_name, float(np.mean(self.success_window)))

        return True


# Environment factory
def make_env(rank, seed=0):
    """This allows it to spawn multiple env copies for parallel training."""

    def _init():
        env = CarEnv(num_random_walls=15)           # create car navigation environment
        env = Monitor(env, info_keywords=("is_success", "termination_reason"))
        env.reset(seed=seed + rank)                 # give each environment a different random seed
        return env
    return _init                                    # return the function itself (not the env)



def main():

    # Create vectorized environments
    NUM_ENVS = 8
    env = SubprocVecEnv([make_env(i) for i in range(NUM_ENVS)])     # create 8 environments running in parallel processes


    env = VecNormalize(
        env,
        norm_obs=True,                  # normalize observations
        norm_reward=True,               # normalize rewards
        clip_obs=10.0                   # clip extreme normalized values
    )


    # PPO model
    model = PPO(
        "MlpPolicy",                    # neural network policy (fully connected)
        env,
        verbose=1,                      # print training info to console
        device="auto",                  

        learning_rate=3e-4,             # optimizer step size
        n_steps=2048,                   # rollout steps collected per environment before update
        batch_size=256,                 # minibatch size during gradient updates
        n_epochs=8,                     # number of passes over each rollout batch

        gamma=0.99,                     # reward discount factor (future reward importance)
        gae_lambda=0.95,                # bias/variance tradeoff for advantage estimation
        clip_range=0.2,                 # PPO policy update clipping threshold

        ent_coef=0.007,                  # entropy bonus (encourages exploration)

        tensorboard_log=f"./ppo_car_tensorboard/"    # directory for TensorBoard training logs
    )



    # Save checkpoints (This prevents losing training progress if something crashes)
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path="./models/",
        name_prefix="ppo_car"
    )

    success_callback = SuccessRateCallback(window_size=100)

    # Train
    model.learn(
        total_timesteps=10_000_000,
        callback=CallbackList([checkpoint_callback, success_callback]),           # save checkpoints during training
        progress_bar=True
    )

    model.save("ppo_car_final")                 # save the trained policy network


    # save normalization statistics
        # VecNormalize keeps running statistics for scaling obs/rewards.
        # These MUST be saved or evaluation will break.
    env.save("vecnormalize.pkl")


    env.close()                                 # cleanly shut everything down
    
    

if __name__ == "__main__":
    main()   