import matplotlib.pyplot as plt
from stable_baselines3.common.results_plotter import load_results, ts2xy

log_folder = "./logs/"

x, y = ts2xy(load_results(log_folder), "timesteps")

plt.plot(x, y)
plt.xlabel("Timesteps")
plt.ylabel("Episode Reward")
plt.title("Training Progress")
plt.show()