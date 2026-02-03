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
