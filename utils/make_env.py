import gym

def make_env(env_id="CartPole-v1"):
    return gym.make(env_id)
