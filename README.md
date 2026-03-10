## CS 4641 

### Github Pages:
Read more on [GitHub Pages](https://github.gatech.edu/pages/wzheng316/cs4641-team12/)

### Setup:
```bash
conda env create -f environment.yaml

module load anaconda3 # on Pace
conda activate bullet_env
```

### Pace:
- If you are getting `Permission Denied`, do `chmod +x train_gpu.sh`

### Update Environment:
```bash
conda env update -f environment.yaml
```

### Run:
```bash
python3 -m src.main            # initial testing
python3 -m src.train.train_ppo # training
```