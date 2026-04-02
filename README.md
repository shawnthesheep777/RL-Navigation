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
├── analysis.py
│   └── Visualizer to consolidate plots from models (matplotlib)
├── environment.yaml
│   └── Conda environment specification
├── train_gpu.sh
│   └── Helper script to launch GPU training jobs on PACE
├── train_ppo.sbatch
│   └── SLURM batch script for PPO training on PACE
├── ppo_car_final.zip
│   └── Exported final trained PPO model
├── vecnormalize.pkl
│   └── Saved normalization statistics for inference/evaluation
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
│   ├── car_data.csv
│   │   └── Sample env data
│   └── GanttChart.xlsx
│       └── GanttChart
│
└── src/
    ├── main.py
    │   └── Entry point for initial local simulation testing
    ├── urdf/
    │   └── Robot and world URDF assets
    ├── images/
    │   └── Terrain and texture image assets (currently unused)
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
    │   ├── data.py
    │   │   └── Utility for saving environment data to CSV
    │   └── hills.py
    │       └── Hilly terrain generation (currently unused)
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



# Training Using PPO

### PACE (Browswer):
1. Visit: https://ondemand-ice.pace.gatech.edu/pun/sys/dashboard/ and navigate to files on the top
2. Git clone the project in the pace terminal (Note: Run git pull origin main to update if needed)
4. cd into project (ls to check)
5. Run below:
```bash
sbatch train_gpu.sh
sacct -u <gtID> # view job status
cat ppo_car.out # output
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
sbatch train_ppo.sbatch
sbatch train_td3.sbatch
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


# Training Using TD3

## To run td3 training script on Ubuntu (Bash)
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
sbatch train_td3.sbatch
```
-check to see if job is still running
```bash
watch squeue -u $USER
```

## To run td3 training script on Ubuntu (Bash)
```bash
chmod +x run_td3.sh
./run_td3.sh
```

## To run td3 training script on Windows (Powershell)
```powershell
.\run_td3.ps1
```
