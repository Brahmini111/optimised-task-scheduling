from env.energy_model import compute_energy

class VM:
    def __init__(self, vm_id, mips, power_max):
        self.vm_id = vm_id
        self.mips = mips
        self.power_max = power_max

        self.current_time = 0.0
        self.total_busy_time = 0.0
        self.energy_consumed = 0.0

    def assign_task(self, task):
        exec_time = task.length / self.mips
        start_time = max(self.current_time, task.submit_time)
        finish_time = start_time + exec_time

        self.total_busy_time += exec_time
        self.current_time = finish_time

        # utilization during VM lifetime so far
        util = self.total_busy_time / max(self.current_time, 1e-6)

        # energy update (so baselines also get energy)
        energy = compute_energy(exec_time, util, self.power_max)
        self.energy_consumed += energy

        return exec_time

    @property
    def utilization(self):
        # Used by ACO/RAPTS baseline logic
        return self.total_busy_time / max(self.current_time, 1e-6)

    def reset(self):
        self.current_time = 0.0
        self.total_busy_time = 0.0
        self.energy_consumed = 0.0
