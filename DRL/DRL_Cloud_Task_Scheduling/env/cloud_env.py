import gym
from gym import spaces
import numpy as np
import pandas as pd

from env.task import Task
from env.vm import VM


class CloudEnv(gym.Env):
    def __init__(self, task_file, num_vms=5):
        super(CloudEnv, self).__init__()

        if task_file is None:
            raise ValueError("task_file cannot be None for CSV streaming mode.")

        # ✅ Load tasks once with optimized settings
        self.tasks_df = pd.read_csv(
            task_file,
            dtype={
                'job_id': 'int64',
                'run_time': 'float32',
                'submit_time': 'float32',
                'req_processors': 'int32',
                'norm_run_time': 'float32'
            },
            low_memory=False,
            engine='c'  # Use C engine for faster parsing
        )

        self.num_vms = num_vms
        self.task_pointer = 0  # dynamic pointer

        # Create VMs
        self.vms = [
            VM(vm_id=i, mips=1000 + i * 500, power_max=150 + i * 30)
            for i in range(num_vms)
        ]

        # Action: choose VM
        self.action_space = spaces.Discrete(num_vms)

        # State: VM loads (0..1 normalized) + current task size (0..1)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(num_vms + 1,), dtype=np.float32
        )

    def reset(self, shuffle=True):
        """
        Reset the environment.
        
        Args:
            shuffle: If True, shuffle tasks (for training). If False, keep original order (for fair evaluation).
        """
        if shuffle:
            # ✅ Shuffle each episode so DRL actually learns during training
            self.tasks_df = self.tasks_df.sample(frac=1).reset_index(drop=True)
        else:
            # For evaluation, sort by submit_time to ensure fair comparison
            if 'submit_time' in self.tasks_df.columns:
                self.tasks_df = self.tasks_df.sort_values('submit_time').reset_index(drop=True)

        self.task_pointer = 0
        for vm in self.vms:
            vm.reset()

        return self._get_state()

    def _get_next_task(self):
        if self.task_pointer >= len(self.tasks_df):
            return None

        row = self.tasks_df.iloc[self.task_pointer]
        self.task_pointer += 1

        return Task(
            job_id=int(row["job_id"]),
            length=float(row["run_time"]),
            submit_time=float(row["submit_time"]),
            processors=int(row["req_processors"])
        )

    def _get_state(self):
        # Use VM current finish times as "load"
        loads = np.array([vm.current_time for vm in self.vms], dtype=np.float32)
        max_load = float(loads.max()) if loads.size else 0.0
        loads_norm = loads / (max_load + 1e-6)  # normalize to 0..1

        # Current task size (normalized) or 0 if no next task
        if self.task_pointer >= len(self.tasks_df):
            task_size = 0.0
        else:
            task_size = float(self.tasks_df.iloc[self.task_pointer]["norm_run_time"])

        return np.concatenate([loads_norm, [task_size]]).astype(np.float32)

    def step(self, action):
        task = self._get_next_task()

        if task is None:
            return np.zeros(self.num_vms + 1, dtype=np.float32), 0.0, True, {}

        vm = self.vms[int(action)]

        # Track energy before scheduling to compute incremental energy
        energy_before = vm.energy_consumed

        exec_time = vm.assign_task(task)

        energy_after = vm.energy_consumed
        delta_energy = energy_after - energy_before

        # ✅ Reward: minimize time + energy (incremental)
        reward = - (exec_time + 0.001 * delta_energy)

        next_state = self._get_state()
        done = self.task_pointer >= len(self.tasks_df)

        return next_state, float(reward), done, {}

    def get_metrics(self):
        makespan = max(vm.current_time for vm in self.vms)
        total_energy = sum(vm.energy_consumed for vm in self.vms)

        utilization = np.mean([
            vm.total_busy_time / max(vm.current_time, 1e-6)
            for vm in self.vms
        ])

        return {
            "makespan": makespan,
            "energy": total_energy,
            "utilization": utilization
        }
