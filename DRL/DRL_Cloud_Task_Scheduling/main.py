import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_dqn import train
from evaluation.evaluate import evaluate_algorithms

def main():
    print("\n🚀 DRL-Based Cloud Task Scheduling System")

    # ---------------- USER INPUT ----------------
    csv_path = input(
        "\nEnter path to workload CSV file (e.g., data/processed_tasks.csv): "
    ).strip()

    if not os.path.exists(csv_path):
        print("❌ File not found. Please check the path.")
        return

    print("\nSelect scheduling mode:")
    print("1. Compare existing schedulers only")
    print("2. Compare existing schedulers + DRL (proposed)")

    choice = input("Enter choice (1/2): ").strip()

    if choice not in ["1", "2"]:
        print("❌ Invalid choice")
        return

    # ---------------- TRAIN DRL ----------------
    if choice == "2":
        episodes = int(input("\nEnter number of training episodes (e.g., 300): "))
        num_vms = int(input("Enter number of VMs (e.g., 5): "))

        print("\n🔹 Training DRL scheduler...")
        train(
            input_mode="1",
            num_vms=num_vms,
            episodes=episodes
        )

    # ---------------- EVALUATION ----------------
    print("\n🔹 Evaluating schedulers...")
    evaluate_algorithms(csv_path)

    # ---------------- GRAPHS ----------------
    print("\n📊 Generating comparison graphs...")
    os.system("cd results/plots && python plot_makespan.py")
    os.system("cd results/plots && python plot_energy.py")
    os.system("cd results/plots && python plot_utilization.py")

    print("\n✅ Execution completed successfully!")
    print("📁 Results saved in: results/")

if __name__ == "__main__":
    main()
