
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Read existing evaluation summaries
files = {
    "h=3": RESULTS / "denoise_h3" / "denoise_summary_comparison.csv",
    "h=5": RESULTS / "denoise_summary_comparison.csv",
    "h=7": RESULTS / "denoise_h7" / "denoise_summary_comparison.csv",
}

summaries = {}

for strength, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")

    summaries[strength] = pd.read_csv(
        path,
        index_col=["experiment", "method"]
    )

# Collect baseline and denoising results
rows = []
methods = ["Input", "Histogram", "CLAHE", "Gamma", "Retinex", "cnn", "unet"]

# Baseline: use the without-denoising results from h=5 report
baseline = summaries["h=5"]

for method in methods:
    values = baseline.loc[("Without Denoising", method)]

    rows.append({
        "strength": "No Denoising",
        "method": method,
        **values.to_dict()
    })

# Denoising results for each strength
for strength, summary in summaries.items():
    for method in methods:
        values = summary.loc[("With Denoising", method)]

        rows.append({
            "strength": strength,
            "method": method,
            **values.to_dict()
        })

master = pd.DataFrame(rows)

master.to_csv(
    RESULTS / "strength_master_comparison.csv",
    index=False
)

# Print CNN and U-Net comparison
print("\nCNN AND U-NET COMPARISON:")
print(
    master[master["method"].isin(["cnn", "unet"])]
    .round(5)
    .to_string(index=False)
)

# Generate charts for all methods
for metric in ["psnr", "ssim", "mae", "mse"]:
    pivot = master.pivot(
        index="method",
        columns="strength",
        values=metric
    )

    pivot = pivot[["No Denoising", "h=3", "h=5", "h=7"]]

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        title=f"{metric.upper()} - Denoising Strength Comparison"
    )

    ax.set_xlabel("Enhancement Method")
    ax.set_ylabel(metric.upper())

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"strength_{metric}_comparison.png",
        dpi=180
    )

    plt.close()

print("\nMaster comparison completed!")
print("Saved:", RESULTS / "strength_master_comparison.csv")
print("Charts saved in:", RESULTS)
