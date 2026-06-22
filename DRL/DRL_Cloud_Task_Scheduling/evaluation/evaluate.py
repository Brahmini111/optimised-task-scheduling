import os
import sys

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from env.cloud_env import CloudEnv
from env.task import Task

from baselines.fcfs import fcfs_schedule
from baselines.round_robin import round_robin_schedule
from baselines.aco import ACOScheduler
from baselines.rapts import rapts_schedule

from evaluation.metrics import compute_metrics

from agents.dqn_agent import DQNAgent

def _get_model_path(num_vms):
    """Get model path based on number of VMs"""
    return f"results/dqn_model_{num_vms}vms.pth"


def _load_tasks_as_objects(task_file):
    """Optimized task loading using vectorized operations"""
    df = pd.read_csv(
        task_file,
        dtype={
            'job_id': 'int64',
            'run_time': 'float32',
            'submit_time': 'float32',
            'req_processors': 'int32'
        },
        low_memory=False,
        engine='c'  # Use C engine for faster parsing
    )
    
    # Use vectorized operations - convert to numpy arrays first for speed
    job_ids = df["job_id"].values.astype(np.int64)
    lengths = df["run_time"].values.astype(np.float32)
    submit_times = df["submit_time"].values.astype(np.float32)
    processors = df["req_processors"].values.astype(np.int32)
    
    # Create tasks using numpy arrays (faster than zip)
    tasks = [
        Task(
            job_id=int(job_id),
            length=float(length),
            submit_time=float(submit_time),
            processors=int(processor)
        )
        for job_id, length, submit_time, processor in zip(
            job_ids, lengths, submit_times, processors
        )
    ]
    return df, tasks


def evaluate_drl(task_file, num_vms=5):
    """
    Runs the environment using the trained DQN model and returns DRL metrics.
    Uses same task order as baselines for fair comparison.
    """
    MODEL_PATH = _get_model_path(num_vms)
    if not os.path.exists(MODEL_PATH):
        return None  # DRL not available

    env = CloudEnv(task_file, num_vms=num_vms)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load(MODEL_PATH)

    # Don't shuffle for evaluation - use same order as baselines
    state = env.reset(shuffle=False)
    done = False

    while not done:
        action = agent.select_action_greedy(state)  # evaluation mode
        state, reward, done, _ = env.step(action)

    return compute_metrics(env)


def evaluate_algorithms(task_file, include_drl=True, num_vms=5):
    results = []

    # Load tasks (for baselines) - ensure sorted by submit_time for fair comparison
    df, tasks = _load_tasks_as_objects(task_file)
    
    # Sort tasks by submit_time to ensure consistent ordering across all algorithms
    # Use numpy argsort for faster sorting (much faster than Python's sorted)
    if len(tasks) > 0:
        submit_times = np.array([t.submit_time for t in tasks], dtype=np.float32)
        sorted_indices = np.argsort(submit_times)
        tasks = [tasks[i] for i in sorted_indices]

    # ---------------- FCFS ----------------
    env = CloudEnv(task_file, num_vms=num_vms)
    env.reset(shuffle=False)  # Don't shuffle for fair comparison
    fcfs_schedule(tasks, env.vms)
    results.append({"algorithm": "FCFS", **compute_metrics(env)})

    # ------------- Round Robin -------------
    env = CloudEnv(task_file, num_vms=num_vms)
    env.reset(shuffle=False)  # Don't shuffle for fair comparison
    round_robin_schedule(tasks, env.vms)
    results.append({"algorithm": "Round Robin", **compute_metrics(env)})

    # ---------------- ACO ------------------
    env = CloudEnv(task_file, num_vms=num_vms)
    env.reset(shuffle=False)  # Don't shuffle for fair comparison
    aco = ACOScheduler(num_vms=len(env.vms))
    aco.schedule(tasks, env.vms)
    results.append({"algorithm": "ACO", **compute_metrics(env)})

    # ---------------- RAPTS ----------------
    env = CloudEnv(task_file, num_vms=num_vms)
    env.reset(shuffle=False)  # Don't shuffle for fair comparison
    rapts_schedule(tasks, env.vms)
    results.append({"algorithm": "RAPTS", **compute_metrics(env)})

    # ---------------- DRL ------------------
    if include_drl:
        drl_metrics = evaluate_drl(task_file, num_vms=num_vms)
        if drl_metrics is not None:
            results.append({"algorithm": "DRL (DQN)", **drl_metrics})
        else:
            # Model not trained yet - try to provide a message
            print("⚠️ Warning: DRL model not found. Make sure training completed successfully.")
            # Don't add None values - skip DRL if model doesn't exist
            # results.append({
            #     "algorithm": "DRL (DQN)",
            #     "makespan": None,
            #     "energy": None,
            #     "utilization": None
            # })

    # Save results
    os.makedirs("results/tables", exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv("results/tables/performance_comparison.csv", index=False)

    print("✅ Evaluation completed")
    print(df)
    return df


if __name__ == "__main__":
    evaluate_algorithms("data/processed_tasks.csv", include_drl=True, num_vms=5)
