"""Train RL agent. Owner: Adarsh Kumar."""
import gymnasium as gym
from deepforge.models.rl import DQNAgent
def main():
    env = gym.make("CartPole-v1"); agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    print("DQN ready for CartPole. Run episodes with agent.act()/remember()/learn().")
if __name__ == "__main__": main()
