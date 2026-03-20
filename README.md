## CS 4641 

### Github Pages:
Read more on [GitHub Pages](https://github.gatech.edu/pages/wzheng316/cs4641-team12/)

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

### PACE:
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


### Pace flow ben's using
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
```
-check to see if job is still running
```bash
watch squeue -u $USER
```
*after training, one option to visualize stuff is to push the created log files back to the origin branch, and then do gui stuff (plotting, model-visualization) on my pc...


### Junyi's training pipeline
train:
```bash
sbatch run_sweep.sh # You can change the hyperparameters in this script directly
```

Visualize:
```bash
tensorboard --logdir ./logs  # Tensorboard
python -m src.train.analysis_run \
--log_dir logs/[walls3_lidar0_lr0.0003_ent0.01_ns1024_2026_03_12_23_50_01]

for d in logs/walls*; do
    python -m src.train.analysis_run --log_dir "$d" 2>/dev/null
done
```
* Note: Substitute with the file or using shell commands. For this long file name, i usually copy from the tensorboard directly. Remember to remove the final /PPO_1 !


### Plot training results
```bash
python -m src.train.plot_results                            # plot all runs
python -m src.train.plot_results run_2026_03_11_14_02_33    # plot specific run -- change run to match desired
```
*Note: runs can be found in the logs folder. every iteration of train_ppo creates a new run<br>
**Also, the plot_results.py script generates a plot and saves it in the logs folder under the pertinent run...

### visualize a trained model
```bash
python -m src.train.vis_trained_policy --run walls3_lidar0_lr0.0003_ent0.0_ns2048_2026_03_13_03_54_45    #change run to match desired
```

### git reminders
```bash
git add .       #stage all current changes
git commit -m   #commit changes
git push        #push commit to remote
```