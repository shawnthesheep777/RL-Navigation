## CS 4641 

### Github Pages:
Read more on [GitHub Pages](https://github.gatech.edu/pages/wzheng316/cs4641-team12/)

### Setup:
```bash
conda env create -f environment.yaml
conda activate bullet_env
```

### PACE:
If you are getting `Permission Denied`, do `chmod +x train_gpu.sh` <br>
Conda Errors: `module load anaconda3`
```bash
sbatch train_gpu.sh
sacct -u <gtID> # view job status
cat ppo_car.out # output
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
