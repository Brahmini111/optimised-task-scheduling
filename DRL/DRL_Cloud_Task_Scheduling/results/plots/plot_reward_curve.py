import matplotlib.pyplot as plt

rewards = []

with open("../logs/training_log.txt", "r") as f:
    for line in f:
        if "Reward" in line:
            rewards.append(float(line.split(":")[-1]))

plt.figure()
plt.plot(rewards)
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.title("DRL Training Reward Curve")
plt.tight_layout()
plt.savefig("reward_curve.png")
plt.show()
