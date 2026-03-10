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