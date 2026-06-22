def rapts_schedule(tasks, vms):
    """
    Sort tasks by length and assign to least loaded VM.
    """
    tasks = sorted(tasks, key=lambda t: t.length, reverse=True)

    for task in tasks:
        vm = min(vms, key=lambda v: v.utilization)
        vm.assign_task(task)

    return vms
