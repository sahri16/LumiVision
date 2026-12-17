
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

files = {
    "h=3": RESULTS / "denoise_h3" / "denoise_per_image_comparison.csv",
    "h=5": RESULTS / "denoise_per_image_comparison.csv",
    "h=7": RESULTS / "denoise_h7" / "denoise_per_image_comparison.csv",
}

data = {}

for strength, path in files.items():
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    baseline = df[df["experiment"] == "Without Denoising"].copy()
    denoised = df[df["experiment"] == "With Denoising"].copy()

    data[strength] = (baseline, denoised)

# Use h=5 file for the common no-denoising baseline
baseline = data["h=5"][0]

metrics = {
    "psnr": "higher",
    "ssim": "higher",
    "mae": "lower",
    "mse": "lower"
}

summary_rows = []
test_rows = []

for method in ["cnn", "unet", "Histogram", "Gamma", "CLAHE", "Retinex"]:

    base = baseline[baseline["method"] == method].set_index("image")

    for strength, (base_df, denoised_df) in data.items():

        current = denoised_df[
            denoised_df["method"] == method
        ].set_index("image")

        common = base.index.intersection(current.index)

        if len(common) != 15:
            raise ValueError(
                f"Expected 15 matching images for {method}, {strength}; "
                f"found {len(common)}"
            )

        for metric, direction in metrics.items():

            before = base.loc[common, metric]
            after = current.loc[common, metric]

            delta = after - before

            if direction == "higher":
                wins = int((delta > 0).sum())
                losses = int((delta < 0).sum())
            else:
                wins = int((delta < 0).sum())
                losses = int((delta > 0).sum())

            summary_rows.append({
                "method": method,
                "strength": strength,
                "metric": metric,
                "baseline_mean": before.mean(),
                "denoised_mean": after.mean(),
                "mean_change": delta.mean(),
                "std_change": delta.std(),
                "improved_images": wins,
                "worse_images": losses,
                "unchanged_images": int((delta == 0).sum())
            })

            # Paired Wilcoxon signed-rank test
            if (delta != 0).any():
                try:
                    statistic, pvalue = wilcoxon(
                        after, before,
                        alternative="two-sided"
                    )
                except ValueError:
                    statistic, pvalue = float("nan"), float("nan")
            else:
                statistic, pvalue = 0.0, 1.0

            test_rows.append({
                "method": method,
                "strength": strength,
                "metric": metric,
                "wilcoxon_statistic": statistic,
                "p_value": pvalue
            })

summary = pd.DataFrame(summary_rows)
tests = pd.DataFrame(test_rows)

summary.to_csv(
    RESULTS / "per_image_strength_analysis.csv",
    index=False
)

tests.to_csv(
    RESULTS / "paired_wilcoxon_tests.csv",
    index=False
)

print("\nCNN IMAGE-LEVEL ANALYSIS:")
print(
    summary[summary["method"] == "cnn"]
    .round(5)
    .to_string(index=False)
)

print("\nU-NET IMAGE-LEVEL ANALYSIS:")
print(
    summary[summary["method"] == "unet"]
    .round(5)
    .to_string(index=False)
)

print("\nCNN PAIRED WILCOXON TESTS:")
print(
    tests[tests["method"] == "cnn"]
    .round(5)
    .to_string(index=False)
)

print("\nAnalysis completed successfully!")
print("Saved:", RESULTS / "per_image_strength_analysis.csv")
print("Saved:", RESULTS / "paired_wilcoxon_tests.csv")
