
# to visualize training stats in real time, run: tensorboard --logdir ./ppo_car_tensorboard/

import gymnasium as gym
import numpy as np
import os
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from src.envs.env1 import CarEnv

# Ensure save directories exist
os.makedirs("./models/", exist_ok=True)
os.makedirs("./ppo_car_tensorboard/", exist_ok=True)

# Environment factory
def make_env(rank, seed=0):
    """ This allows it to spawn multiple env copies for parallel training. """
    def _init():
        env = CarEnv(num_random_walls=15)           # create car navigation environment
        env = Monitor(env)                          # record episode reward, length, etc.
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
        device="cuda",                   # added this bc it was throwing a warning -- should i keep? idk if slows performance...

        learning_rate=1e-3,             # optimizer step size
        n_steps=2048,                   # rollout steps collected per environment before update
        batch_size=512,                 # minibatch size during gradient updates
        n_epochs=10,                    # number of passes over each rollout batch

        gamma=0.99,                     # reward discount factor (future reward importance)
        gae_lambda=0.95,                # bias/variance tradeoff for advantage estimation
        clip_range=0.5,                 # PPO policy update clipping threshold

        ent_coef=0.035,                  # entropy bonus (encourages exploration)

        tensorboard_log="./ppo_car_tensorboard/"    # directory for TensorBoard training logs
    )

    # Save checkpoints (This prevents losing training progress if something crashes)
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path="./models/",
        name_prefix="ppo_car"
    )

    # Train
    model.learn(
        #total_timesteps=10_000_000,             # total environment steps to train for
        total_timesteps=2000000,
        callback=checkpoint_callback,           # save checkpoints during training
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