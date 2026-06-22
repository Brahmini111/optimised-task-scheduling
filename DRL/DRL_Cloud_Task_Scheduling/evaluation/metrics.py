def compute_metrics(env):
    """
    Extract metrics from the environment
    """
    metrics = env.get_metrics()

    return {
        "makespan": metrics["makespan"],
        "energy": metrics["energy"],
        "utilization": metrics["utilization"]
    }
