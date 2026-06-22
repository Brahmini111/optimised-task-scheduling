import os
import sys
import numpy as np

# 🔧 ADD PROJECT ROOT TO PYTHON PATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cloud_env import CloudEnv
from agents.dqn_agent import DQNAgent
from training.hyperparameters import *

# ======================
# Paths
# ======================
TASK_FILE = "data/processed_tasks.csv"
LOG_PATH = "results/logs/training_log.txt"

os.makedirs("results/logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

def train(input_mode="1", num_vms=5, episodes=300, task_file=None):
    """
    Train DQN agent on task scheduling environment.
    
    Args:
        input_mode: Input mode (legacy parameter, kept for compatibility)
        num_vms: Number of virtual machines
        episodes: Number of training episodes
        task_file: Path to task CSV file. If None, uses default TASK_FILE
    """
    if task_file is None:
        task_file = TASK_FILE
    
    # Model path includes num_vms to avoid compatibility issues
    MODEL_PATH = f"results/dqn_model_{num_vms}vms.pth"
    
    env = CloudEnv(task_file, num_vms=num_vms)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=LEARNING_RATE,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE
    )

    with open(LOG_PATH, "w") as log_file:
        for episode in range(1, episodes + 1):
            state = env.reset()
            done = False
            total_reward = 0.0

            while True:
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)

                agent.store_transition(state, action, reward, next_state, done)
                agent.update()

                state = next_state
                total_reward += reward

                if done:
                    break


            # Update target network
            if episode % TARGET_UPDATE_INTERVAL == 0:
                agent.update_target_network()

            # Logging
            log_line = f"Episode {episode} | Reward: {total_reward:.2f}\n"
            log_file.write(log_line)

            if episode % 10 == 0:
                print(log_line.strip())

    agent.save(MODEL_PATH)
    print("✅ Training completed. Model saved to:", MODEL_PATH)
    return MODEL_PATH

if __name__ == "__main__":
    train()
