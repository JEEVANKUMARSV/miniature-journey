import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from utils.make_env import make_env

def main():
    total_timesteps = int(os.environ.get("TOTAL_TIMESTEPS", 100_000))
    log_dir = "logs"
    models_dir = "models"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    env = DummyVecEnv([lambda: make_env("CartPole-v1")])
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)
    model.learn(total_timesteps=total_timesteps)
    model.save(os.path.join(models_dir, "ppo_cartpole"))

if __name__ == "__main__":
    main()
