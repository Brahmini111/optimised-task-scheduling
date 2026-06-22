def compute_energy(exec_time, utilization, power_max):
    """
    Simple linear energy model
    """
    power = utilization * power_max
    energy = power * exec_time
    return energy
    