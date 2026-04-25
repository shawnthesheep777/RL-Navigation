## CS 4641 

### Github Pages:
Read more on [GitHub Pages](https://github.gatech.edu/pages/wzheng316/cs4641-team12/)


### Directory Walkthrough:
```text
.
├── models/
│   └── Saved model checkpoints from training
├── logs/
│   └── Per-run training logs, configs, and generated plots (PPO_1 folder has tensorboard logs)
├── output/
│   └── PACE/SLURM job stdout files
├── analysis_run.py
│   └── Visualizer to consolidate plots from models (matplotlib)
├── environment.yaml
│   └── Conda environment specification
├── train_ppo.sbatch
│   └── SLURM batch script for PPO training on PACE
├── train_ppo_batch.sh
│   └── Helper script for PPO training on PACE
├── train_sac.sbatch
│   └── SLURM batch script for SAC training on PACE
├── train_sac_batch.sh
│   └── Helper script for SAC training on PACE
├── train_td3.sbatch
│   └── SLURM batch script for TD3 training on PACE
├── train_td3_batch.sh
│   └── Helper script for TD3 training on PACE
├── run_td3.ps1
│   └── Run script for TD3 training
├── run_td3.sh
│   └── Helper script for running TD3
├── ppo_car_final.zip
│   └── Exported final trained PPO model
│
├── docs/
│   ├── videos/
│   │   └── Folder containing embedded videos
│   ├── images/
│   │   └── Folder containing images for github pages
│   ├── index.html
│   │   └── GitHub Pages landing page
│   ├── environment_explanation.html
│   │   └── Explanation of environment (read more)
│   ├── proposal.html
│   │   └── Project proposal page
│   ├── midterm.html
│   │   └── Midterm page
│   ├── final.html
│   │   └── Final report page
│   ├── car_data.csv
│   │   └── Sample env data
│   └── GanttChart.xlsx
│       └── GanttChart
│
└── src/
    ├── main.py
    │   └── Entry point for initial local simulation testing
    ├── urdf/
    │   └── Robot and world URDF assets, also contains car texture blender file
    ├── images/
    │   └── PNG textures for walls and ground
    ├── enums/
    │   └── Contains termination state enum
    │
    ├── envs/
    │   └── env1.py
    │       └── Primary driving environment used for PPO training
    │
    ├── core/
    │   └── bullet_sim.py
    │       └── PyBullet simulation setup and stepping utilities
    │
    ├── control/
    │   └── control.py
    │       └── Action-to-motion control implementation
    │
    ├── objects/
    │   ├── arena.py
    │   │   └── Border and random wall generation for the simulation
    │   ├── car.py
    │   │   └── Car object definition using URDF
    │   └── data.py
    │       └── Utility for saving environment data to CSV
    │
    ├── sensors/
    │   ├── lidar.py
    │   │   └── Baseline LiDAR sensor implementation
    │   ├── fast_lidar.py
    │   │   └── Optimized LiDAR implementation for faster scans
    │   └── ben_lidar.py
    │       └── Alternate/custom LiDAR implementation
    │
    └── train/
        ├── check_env.py
        │   └── Environment compatibility checks for RL tooling
        ├── test_env.py
        │   └── Quick environment smoke tests
        ├── train_ppo.py
        │   └── Main PPO training script for the car environment
        ├── train_ppo_old.py
        │   └── Older PPO training script kept for reference
        ├── plot_results.py
        │   └── Generates reward and episode plots from training logs
        └── vis_trained_policy.py
            └── Visualizes a trained PPO policy in simulation
```

### Setup:
```bash
conda env create -f environment.yaml
conda activate bullet_env
```

### Update Environment:
```bash
conda env update -f environment.yaml
```

### Run:
```bash
python3 -m src.main            # initial testing
python3 -m src.train.train_ppo # training
```

The Gym environment now uses an RRT controller for the target car by default,
creating a chase-evasion setup where the trained policy controls the seeker and
the target plans evasive motion around arena walls. To reproduce older
stationary-target runs, pass `--stationary-target` to the training scripts or
construct `CarEnv(moving_target=False)` directly.

### PPO hyperparameter runs
```bash
python -m src.train.train_ppo \
  --run-name ppo_lr3e4_bs512_hw2 \
  --learning-rate 3e-4 \
  --batch-size 512 \
  --heading-weight 2 \
  --total-timesteps 2000000
```

Run a batch of named PPO experiments in parallel:
```bash
chmod +x train_ppo_batch.sh
./train_ppo_batch.sh
```

Notes:
- Edit the `RUNS` array in `train_ppo_batch.sh` to change hyperparameters.
- On PACE, `train_ppo_batch.sh` submits a SLURM array job through `train_ppo.sbatch`.
- By default the array runs up to 5 tasks at once.
- Training outputs go to `logs/`, and batch metadata goes to `output/<batch_name>/`.
- `sbatch train_ppo.sbatch` by itself still runs one default PPO training job.

### SAC hyperparameter runs
```bash
python -m src.train.train_sac \
  --run-name sac_lr3e4_bs256_tau0005 \
  --learning-rate 3e-4 \
  --batch-size 256 \
  --tau 0.005 \
  --total-timesteps 2000000
```

Run a batch of named SAC experiments in parallel:
```bash
chmod +x train_sac_batch.sh
./train_sac_batch.sh
```

Notes:
- Edit the `RUNS` array in `train_sac_batch.sh` to change hyperparameters.
- On PACE, `train_sac_batch.sh` submits a SLURM array job through `train_sac.sbatch`.
- By default the array runs up to 5 tasks at once.
- SAC outputs go to `logs_sac/`.
- `sbatch train_sac.sbatch` by itself still runs one default SAC training job.

### TD3 hyperparameter runs
```bash
python -m src.train.train_td3 \
  --run-name td3_lr3e4_bs256_tau0005 \
  --learning-rate 3e-4 \
  --batch-size 256 \
  --tau 0.005 \
  --total-timesteps 100000
```

TD3 curriculum learning with weight transfer only:
```bash
python -m src.train.train_td3 \
  --run-name td3_curriculum \
  --learning-rate 3e-4 \
  --batch-size 256 \
  --tau 0.005 \
  --curriculum-stages '[{"name":"easy","total_timesteps":50000,"num_random_walls":5},{"name":"mid","total_timesteps":50000,"num_random_walls":10},{"name":"hard","total_timesteps":100000,"num_random_walls":15}]'
```

Notes:
- Each TD3 curriculum stage starts with a fresh replay buffer.
- TD3 policy weights and `VecNormalize` statistics are transferred from one stage to the next.
- Without `--curriculum-stages`, TD3 keeps the original single-stage behavior and output layout.

Run a batch of named TD3 experiments in parallel:
```bash
chmod +x train_td3_batch.sh
./train_td3_batch.sh
```

Notes:
- Edit the `RUNS` array in `train_td3_batch.sh` to change hyperparameters.
- On PACE, `train_td3_batch.sh` submits a SLURM array job through `train_td3.sbatch`.
- By default the array runs up to 5 tasks at once.
- TD3 outputs go to `logs/`.
- `sbatch train_td3.sbatch` by itself still runs one default TD3 training job.

### PACE (Browswer):
1. Visit: https://ondemand-ice.pace.gatech.edu/pun/sys/dashboard/ and navigate to files on the top
2. Git clone the project in the pace terminal (Note: Run git pull origin main to update if needed)
4. cd into project (ls to check)
5. Helpful commands below:
```bash
sbatch train_<type>.sh
sacct -u <gtID>                     # view job status
scontrol show job <JOB>             # view all logs
cat <training type>_train_<JOB>.out # output
```

If you are getting `Permission Denied`, do `chmod +x train_gpu.sh` <br>
Conda Errors: `module load anaconda3`

### PACE (Locally)
-ssh into pace
```bash
ssh gburdell3@login-ice.pace.gatech.edu
```
-make sure repo on pace is updated to the branch you want (if doing this for the first time, must clone the repo onto pace)<br>
-cd into the repo location on the cluster<br>
-load anaconda module to use conda env 
```bash
module load anaconda3
conda activate bullet_env
```
-train
```bash
sbatch train_ppo.sbatch     # PPO
sbatch train_sac.sbatch     # SAC
sbatch train_td3.sbatch     # TD3
```
-check to see if job is still running
```bash
watch squeue -u $USER
```
*after training, one option to visualize stuff is to push the created log files back to the origin branch, and then do gui stuff (plotting, model-visualization) on my pc...


### Plot training results
```bash
python -m src.train.plot_results                            # plot all runs
python -m src.train.plot_results run_2026_03_11_14_02_33    # plot specific run -- change run to match desired
tensorboard --logdir ./logs                                 # tensorboard graphs
```
*Note: runs can be found in the logs folder. every iteration of train_ppo creates a new run<br>
**Also, the plot_results.py script generates a plot and saves it in the logs folder under the pertinent run...

### visualize a trained model
```bash
python -m src.train.vis_trained_policy --run run_2026_03_11_13_31_24    #change run to match desired
```

### git reminders
```bash
git add .       #stage all current changes
git commit -m   #commit changes
git push        #push commit to remote
```

### TD3 local wrappers
Ubuntu (Bash):
```bash
chmod +x run_td3.sh
./run_td3.sh
./run_td3.sh my_td3_experiment
```

Windows (PowerShell):
```powershell
.\run_td3.ps1
.\run_td3.ps1 my_td3_experiment
```
