import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

df = pd.read_csv("../tables/performance_comparison.csv")

# Filter out rows with None values
df = df.dropna(subset=["utilization"])

# Sort by algorithm name for consistent ordering
df = df.sort_values('algorithm')

plt.figure(figsize=(12, 6))
x_pos = np.arange(len(df["algorithm"]))
plt.plot(x_pos, df["utilization"], marker='^', linewidth=2, markersize=8, 
        color='#2ca02c', label='Resource Utilization')
plt.xlabel("Scheduling Algorithm", fontsize=12)
plt.ylabel("Resource Utilization", fontsize=12)
plt.title("Resource Utilization Comparison", fontsize=14, fontweight='bold')
plt.xticks(x_pos, df["algorithm"], rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.legend()
plt.ylim(bottom=0)
plt.tight_layout()
plt.savefig("utilization.png", dpi=300, bbox_inches='tight')
plt.close()
