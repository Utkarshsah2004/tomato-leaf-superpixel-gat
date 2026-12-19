"""Reproduce all exact float64 five-seed summary statistics and paired hypothesis tests.

Reads `results/multi_seed_results.csv` (20 deterministic runs = 4 GAT models x 5 seeds)
and writes `results/paired_statistical_tests.csv` matching Tables 5-7 of the manuscript.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = REPO_ROOT / "results" / "multi_seed_results.csv"
OUTPUT_CSV = REPO_ROOT / "results" / "paired_statistical_tests.csv"

PROPOSED_MODEL = "Colour Edge + Texture Node GAT"
BASELINES = [
    "Original GAT",
    "Colour-weighted GAT",
    "Colour + Texture Edge-weighted GAT",
]
METRICS = [
    ("Accuracy", "Accuracy (%)", 1.0),
    ("Macro_F1", "Macro F1", 1.0),
    ("Weighted_F1", "Weighted F1", 1.0),
    ("Test_Loss", "Test Loss", 1.0),
]


def main():
    df = pd.read_csv(INPUT_CSV)
    seeds = sorted(df["Seed"].unique().tolist())
    n = len(seeds)
    df_dof = n - 1
    t_crit = float(stats.t.ppf(0.975, df=df_dof))

    print(f"Loaded {len(df)} deterministic runs across {n} seeds: {seeds}\n")
    print("=== Per-Model Summary (Mean +/- Sample SD, ddof=1) ===")
    for model in BASELINES + [PROPOSED_MODEL]:
        sub = df[df["Model"] == model].sort_values("Seed")
        acc_m, acc_s = sub["Accuracy"].mean(), sub["Accuracy"].std(ddof=1)
        mf1_m, mf1_s = sub["Macro_F1"].mean(), sub["Macro_F1"].std(ddof=1)
        wf1_m, wf1_s = sub["Weighted_F1"].mean(), sub["Weighted_F1"].std(ddof=1)
        loss_m, loss_s = sub["Test_Loss"].mean(), sub["Test_Loss"].std(ddof=1)
        print(
            f"{model:36s} | Acc: {acc_m:.2f} +/- {acc_s:.2f}% | "
            f"Macro F1: {mf1_m:.4f} +/- {mf1_s:.4f} | "
            f"Weighted F1: {wf1_m:.4f} +/- {wf1_s:.4f} | "
            f"Loss: {loss_m:.4f} +/- {loss_s:.4f}"
        )

    prop = df[df["Model"] == PROPOSED_MODEL].sort_values("Seed").reset_index(drop=True)
    rows = []
    print("\n=== Paired Statistical Tests (Proposed E7-Det minus Baseline, df=4) ===")
    for base_name in BASELINES:
        base = df[df["Model"] == base_name].sort_values("Seed").reset_index(drop=True)
        assert list(prop["Seed"]) == list(base["Seed"]), "Seed alignment mismatch!"
        for col, label, scale in METRICS:
            diff = (prop[col].to_numpy(dtype=np.float64) - base[col].to_numpy(dtype=np.float64)) * scale
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1))
            se_d = sd_d / np.sqrt(n)
            ci_low = mean_d - t_crit * se_d
            ci_high = mean_d + t_crit * se_d
            t_stat, p_val = stats.ttest_rel(
                prop[col].to_numpy(dtype=np.float64) * scale,
                base[col].to_numpy(dtype=np.float64) * scale,
            )
            cohen_dz = mean_d / sd_d
            wins = int(np.sum(diff < 0)) if col == "Test_Loss" else int(np.sum(diff > 0))
            rows.append(
                {
                    "comparison": f"{PROPOSED_MODEL} vs. {base_name}",
                    "metric": label,
                    "n_seeds": n,
                    "df": df_dof,
                    "mean_diff": mean_d,
                    "sd_diff": sd_d,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "t_stat": float(t_stat),
                    "p_two_sided": float(p_val),
                    "cohens_dz": float(cohen_dz),
                    "seed_wins": f"{wins}/{n}",
                }
            )
            print(
                f"vs. {base_name:34s} | {label:12s} | diff={mean_d:+.4f} +/- {sd_d:.4f} | "
                f"95% CI=[{ci_low:+.4f}, {ci_high:+.4f}] | t={t_stat:+.4f} | p={p_val:.6f} | d_z={cohen_dz:+.4f}"
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved exact paired statistics to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
