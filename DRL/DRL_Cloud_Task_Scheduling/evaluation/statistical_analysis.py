import pandas as pd

def compute_improvement(df, baseline="FCFS", target="DRL"):
    base = df[df["algorithm"] == baseline].iloc[0]
    tgt = df[df["algorithm"] == target].iloc[0]

    improvement = {
        "makespan_reduction_%":
            (base["makespan"] - tgt["makespan"]) / base["makespan"] * 100,

        "energy_reduction_%":
            (base["energy"] - tgt["energy"]) / base["energy"] * 100,

        "utilization_improvement_%":
            (tgt["utilization"] - base["utilization"]) / base["utilization"] * 100
    }

    return improvement


if __name__ == "__main__":
    df = pd.read_csv("results/tables/performance_comparison.csv")
    improvement = compute_improvement(df)

    print("\n📊 Performance Improvement:")
    for k, v in improvement.items():
        print(f"{k}: {v:.2f}%")
