#!/usr/bin/env python3
"""
Plot foci distribution: WT vs vac8Δ, grouped by day, separate charts for 0.4 and 2 conditions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

d = Path.home() / "Desktop/ML/results_atg8_3days"

# load all per-cell CSVs
all_data = []
for f in sorted(d.glob("*_foci_per_cell_multiexp.csv")):
    df = pd.read_csv(f)
    name = f.name.replace("_foci_per_cell_multiexp.csv", "")
    
    # parse genotype
    if "WT" in name:
        genotype = "WT"
    else:
        genotype = "vac8Δ"
    
    # parse condition (0.4 or 2)
    if "0.4" in name:
        condition = "0.4"
    elif "_2_" in name:
        condition = "2"
    else:
        condition = "unknown"
    
    # parse day
    if "D1" in name:
        day = "D1"
    elif "D2" in name:
        day = "D2"
    elif "D3" in name:
        day = "D3"
    else:
        day = "unknown"
    
    df["image"] = name
    df["genotype"] = genotype
    df["condition"] = condition
    df["day"] = day
    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)
print(f"Total cells: {len(combined)}")
print(f"Conditions: {combined['condition'].unique()}")
print(f"Genotypes: {combined['genotype'].unique()}")
print(f"Days: {combined['day'].unique()}")

# max foci for x-axis range
max_foci = int(combined["foci_count"].max())

# one chart per condition
for cond in ["0.4", "2"]:
    sub = combined[combined["condition"] == cond]
    if sub.empty:
        print(f"No data for condition {cond}")
        continue
    
    days = sorted(sub["day"].unique())
    n_days = len(days)
    
    fig, axes = plt.subplots(1, n_days, figsize=(6 * n_days, 5), sharey=True, squeeze=False)
    fig.suptitle(f"Foci Distribution — Condition {cond}%", fontsize=14, fontweight="bold")
    
    for i, day in enumerate(days):
        ax = axes[0][i]
        day_data = sub[sub["day"] == day]
        
        # get distributions for WT and vac8Δ
        foci_range = np.arange(0, max_foci + 1)
        
        wt_data = day_data[day_data["genotype"] == "WT"]["foci_count"]
        vac_data = day_data[day_data["genotype"] == "vac8Δ"]["foci_count"]
        
        wt_counts = np.array([int((wt_data == fc).sum()) for fc in foci_range])
        vac_counts = np.array([int((vac_data == fc).sum()) for fc in foci_range])
        
        # convert to percentages
        wt_total = max(1, len(wt_data))
        vac_total = max(1, len(vac_data))
        wt_pct = wt_counts / wt_total * 100
        vac_pct = vac_counts / vac_total * 100
        
        # trim trailing zeros
        last_nonzero = max(
            max(np.where(wt_counts > 0)[0]) if wt_counts.any() else 0,
            max(np.where(vac_counts > 0)[0]) if vac_counts.any() else 0,
        )
        plot_range = foci_range[:last_nonzero + 2]
        wt_plot = wt_pct[:last_nonzero + 2]
        vac_plot = vac_pct[:last_nonzero + 2]
        
        bar_width = 0.35
        x = np.arange(len(plot_range))
        
        ax.bar(x - bar_width/2, wt_plot, bar_width, label="WT", color="#4CAF50", alpha=0.85)
        ax.bar(x + bar_width/2, vac_plot, bar_width, label="vac8Δ", color="#F44336", alpha=0.85)
        
        ax.set_xlabel("Foci per cell")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in plot_range])
        ax.set_title(f"{day}", fontsize=12)
        
        if i == 0:
            ax.set_ylabel("% of cells")
        
        ax.legend()
        
        # add total cell counts
        wt_total = len(wt_data)
        vac_total = len(vac_data)
        ax.text(0.98, 0.95, f"WT: {wt_total} cells\nvac8Δ: {vac_total} cells",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    out_path = d / f"foci_distribution_condition_{cond}.png"
    plt.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path.name}")

print("\nDone!")
