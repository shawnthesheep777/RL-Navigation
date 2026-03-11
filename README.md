## CS 4641 

### Github Pages:
Read more on [GitHub Pages](https://github.gatech.edu/pages/wzheng316/cs4641-team12/)

### Setup:
```bash
conda env create -f environment.yaml
conda activate bullet_env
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

### Update Environment:
```bash
conda env update -f environment.yaml
```

### Run:
```bash
python3 -m src.main            # initial testing
python3 -m src.train.train_ppo # training
```


### Plot training results
```bash
python -m src.train.plot_results                            # plot all runs
python -m src.train.plot_results run_2026_03_11_14_02_33    # plot specific run
```
