
# to visualize training stats in real time, run: tensorboard --logdir ./ppo_car_tensorboard/
import time
import os
import json
from datetime import datetime

import gymnasium as gym
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from src.envs.env1 import CarEnv

#from src.train.plot_results import plot_run



# Environment factory
def make_env(rank, log_dir, env_params, seed=0):
    def _init():
        env = CarEnv(**env_params)
        env = Monitor(
            env,
            f"{log_dir}/monitor_{rank}.csv",
            info_keywords=("termination_reason",)
        )
        env.reset(seed=seed + rank)
        return env
    return _init



def main():
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_name = (
        f"walls{args.num_random_walls}_"
        f"lidar{int(args.use_lidar)}_"
        f"lr{args.learning_rate}_"
        f"ent{args.ent_coef}_"
        f"ns{args.n_steps}_"
        f"{timestamp}"
    )
    log_dir = f"./logs/{run_name}"
    os.makedirs(log_dir, exist_ok=True)

    env_params = {
        "num_random_walls": 15,
        "steps_max": 1000,
        "step_penalty": 0.01,
        "progress_weight": 5,
        "collision_weight" : 100,
        "goal_reached_weight" : 100
    }
    
    ppo_params = {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 512,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01
    }
    
    NUM_ENVS = 8
    total_timesteps = 10_000_000
    
    
    # Create vectorized environments
    env = SubprocVecEnv(
        [make_env(i, log_dir, env_params) for i in range(NUM_ENVS)]
    )                                                                    # create 8 environments running in parallel processes


    env = VecNormalize(
        env,
        norm_obs=True,                  # normalize observations
        norm_reward=True,               # normalize rewards
        clip_obs=10.0                   # clip extreme normalized values
    )


    # PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        tensorboard_log=log_dir,
        **ppo_params
    )



    # Save checkpoints (This prevents losing training progress if something crashes)
    checkpoint_callback = CheckpointCallback(
        save_freq=200_000,
        save_path="./models/",
        name_prefix="ppo_car"
    )



    # Train
    start_time = time.time()
    model.learn(
        #total_timesteps=10_000_000,             # total environment steps to train for
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,           # save checkpoints during training
        progress_bar=True
    )
    elapsed_time = time.time() - start_time  # in seconds
    
    
    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "ppo_params": ppo_params,
                "num_envs": NUM_ENVS,
                "total_timesteps": total_timesteps,
                "training_time_sec": elapsed_time
            },
            f,
            indent=4
        )

    # save models
    model.save(f"{log_dir}/ppo_car_final")
    env.save(f"{log_dir}/vecnormalize.pkl")

    #plot_run(log_dir)      #add this in later after testing. for now, just call manually

    env.close()                                 # cleanly shut everything down
    
    

if __name__ == "__main__":
    main()   