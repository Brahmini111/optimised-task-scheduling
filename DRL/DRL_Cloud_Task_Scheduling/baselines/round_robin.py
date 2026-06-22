def round_robin_schedule(tasks, vms):
    """
    Cyclic task assignment to VMs.
    """
    for i, task in enumerate(tasks):
        vm_id = i % len(vms)
        vms[vm_id].assign_task(task)

    return vms
