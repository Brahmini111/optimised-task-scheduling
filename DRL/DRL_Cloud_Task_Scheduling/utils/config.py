# =========================
# Cloud Configuration
# =========================

NUM_VMS = 5

VM_MIPS = [1000, 1500, 2000, 2500, 3000]
VM_POWER = [150, 180, 210, 240, 270]

# =========================
# Experiment Configuration
# =========================

RANDOM_SEED = 42
TASK_FILE = "data/processed_tasks.csv"

# =========================
# Results Paths
# =========================

RESULTS_DIR = "results"
MODEL_PATH = "results/dqn_model.pth"
LOG_PATH = "results/logs/training_log.txt"
