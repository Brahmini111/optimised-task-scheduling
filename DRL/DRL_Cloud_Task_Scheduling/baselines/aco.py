import numpy as np

class ACOScheduler:
    def __init__(self, num_vms, alpha=1.0, beta=2.0, evaporation=0.5):
        self.num_vms = num_vms
        self.alpha = alpha
        self.beta = beta
        self.evaporation = evaporation
        self.pheromone = np.ones(num_vms)

    def select_vm(self, vm_loads):
        heuristic = 1 / (np.array(vm_loads) + 1e-6)
        prob = (self.pheromone ** self.alpha) * (heuristic ** self.beta)
        prob = prob / prob.sum()
        return np.random.choice(self.num_vms, p=prob)

    def update_pheromone(self, vm_id):
        self.pheromone *= (1 - self.evaporation)
        self.pheromone[vm_id] += 1.0

    def schedule(self, tasks, vms):
        for task in tasks:
            loads = [vm.utilization for vm in vms]
            vm_id = self.select_vm(loads)
            vms[vm_id].assign_task(task)
            self.update_pheromone(vm_id)

        return vms
