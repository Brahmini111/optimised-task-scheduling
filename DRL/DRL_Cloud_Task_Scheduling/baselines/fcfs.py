def fcfs_schedule(tasks, vms):
    """
    Assign tasks to VMs in arrival order.
    """
    vm_index = 0
    for task in tasks:
        vms[vm_index].assign_task(task)
        vm_index = (vm_index + 1) % len(vms)

    return vms
