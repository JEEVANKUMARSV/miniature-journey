#!/usr/bin/env bash
set -e

# Check git remote
if ! git remote -v | grep -q origin; then
  echo "No 'origin' remote found. Add your remote with:"
  echo "  git remote add origin https://github.com/JEEVANKUMARSV/miniature-journey.git"
  exit 1
fi

# Optional: configure user if not set
git_user_name=$(git config user.name || true)
git_user_email=$(git config user.email || true)
if [ -z "$git_user_name" ] || [ -z "$git_user_email" ]; then
  echo "Git user.name or user.email not set. Setting temporary values."
  git config user.name "Codespace User"
  git config user.email "codespace@example.com"
fi

# Create directories
mkdir -p utils models logs

# Write files
cat > README.md <<'EOF'
# RL Starter — miniature-journey

This repository contains a minimal reinforcement-learning starter scaffold using Stable-Baselines3 (PPO) and OpenAI Gym (CartPole-v1).

What's included
- train.py — train a PPO agent on CartPole-v1 (example)
- evaluate.py — evaluate a saved model
- utils/make_env.py — environment factory
- requirements.txt — Python dependencies
- Dockerfile — optional container to run training
- run.sh — convenience script for local runs
EOF

cat > .gitignore <<'EOF'
__pycache__/
*.py[cod]
.venv/
models/
logs/
EOF

cat > requirements.txt <<'EOF'
stable-baselines3
gym
torch
numpy
matplotlib
pandas
tensorboard
EOF

cat > train.py <<'EOF'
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
EOF

cat > evaluate.py <<'EOF'
import argparse
import gym
from stable_baselines3 import PPO

def run_eval(model_path, env_id="CartPole-v1", episodes=10, render=False):
    env = gym.make(env_id)
    model = PPO.load(model_path)
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total = 0.0
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total += reward
            if render:
                env.render()
        print(f"Episode {ep+1}: reward={total}")
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=False, default="models/ppo_cartpole.zip")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    run_eval(args.model, env_id=args.env, episodes=args.episodes, render=args.render)
EOF

mkdir -p utils
cat > utils/make_env.py <<'EOF'
import gym

def make_env(env_id="CartPole-v1"):
    return gym.make(env_id)
EOF

cat > Dockerfile <<'EOF'
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
ENV TOTAL_TIMESTEPS=100000
CMD ["python", "train.py"]
EOF

cat > run.sh <<'EOF'
#!/usr/bin/env bash
set -e
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python train.py
EOF
chmod +x run.sh

# Create branch and commit
git checkout -b rl-starter
git add .
git commit -m "Add RL starter scaffold (PPO + CartPole)"
git push -u origin rl-starter

echo "Done: branch 'rl-starter' pushed to origin."