
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from skimage.metrics import (
    structural_similarity,
    peak_signal_noise_ratio
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import build
from data import pairs, read, tensor
from traditional import enhance


def predict(model, rgb):
    with torch.inference_mode():
        y = model(tensor(rgb).unsqueeze(0))[0]
        y = y.permute(1, 2, 0).cpu().numpy()

    return np.uint8(np.clip(np.round(y * 255), 0, 255))


def denoise_image(rgb, strength=5):
    return cv2.fastNlMeansDenoisingColored(
        rgb,
        None,
        h=strength,
        hColor=strength,
        templateWindowSize=7,
        searchWindowSize=21
    )


def save_comparison(images, ground_truth, output_path):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    for ax in axes.flat:
        ax.axis("off")

    display_images = images + [("Ground truth", ground_truth)]

    for ax, (name, image) in zip(axes.flat, display_images):
        ax.imshow(image)
        ax.set_title(name)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="datasets/LOL/eval15"
    )

    parser.add_argument(
        "--denoise-strength",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if not 1 <= args.denoise_strength <= 10:
        raise ValueError("Denoise strength must be between 1 and 10.")

    results_root = Path("results")
    results_root.mkdir(exist_ok=True)

    output = results_root / f"denoise_h{args.denoise_strength}"
    output.mkdir(exist_ok=True)

    methods = {
        name: (lambda x, name=name: enhance(x, name))
        for name in [
            "Input",
            "Histogram",
            "CLAHE",
            "Gamma",
            "Retinex"
        ]
    }

    # Load trained deep learning models
    for name in ["cnn", "unet"]:

        checkpoint = Path(f"checkpoints/{name}.pt")

        if checkpoint.exists():
            model = build(name)

            model.load_state_dict(
                torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=True
                )
            )

            model.eval()

            methods[name] = (
                lambda x, model=model: predict(model, x)
            )

        else:
            print(f"Skipping {name}: checkpoint not found.")

    rows = []

    image_pairs = pairs(args.data)

    print(f"Evaluation images: {len(image_pairs)}")
    print(f"Methods: {list(methods.keys())}")
    print(f"Denoising strength: {args.denoise_strength}")

    for index, (low_path, high_path) in enumerate(image_pairs):

        original = read(low_path)
        ground_truth = read(high_path)

        if original.shape != ground_truth.shape:
            raise ValueError(f"Image shape mismatch: {low_path}")

        # Prepare denoised image and measure preprocessing time
        start = time.perf_counter()

        denoised = denoise_image(
            original,
            args.denoise_strength
        )

        denoise_ms = (
            time.perf_counter() - start
        ) * 1000

        conditions = [
            ("Without Denoising", original, 0.0),
            ("With Denoising", denoised, denoise_ms)
        ]

        for condition, input_image, preprocessing_ms in conditions:

            comparison_images = []

            for method_name, method_function in methods.items():

                start = time.perf_counter()

                enhanced_image = method_function(input_image)

                method_ms = (
                    time.perf_counter() - start
                ) * 1000

                # Include denoising time in the complete pipeline time
                total_ms = preprocessing_ms + method_ms

                error = (
                    enhanced_image.astype(np.float32)
                    - ground_truth.astype(np.float32)
                ) / 255.0

                psnr = peak_signal_noise_ratio(
                    ground_truth,
                    enhanced_image,
                    data_range=255
                )

                ssim = structural_similarity(
                    ground_truth,
                    enhanced_image,
                    channel_axis=2,
                    data_range=255
                )

                mae = np.abs(error).mean()
                mse = (error ** 2).mean()

                rows.append({
                    "image": low_path.name,
                    "experiment": condition,
                    "method": method_name,
                    "psnr": psnr,
                    "ssim": ssim,
                    "mae": mae,
                    "mse": mse,
                    "ms": total_ms
                })

                comparison_images.append(
                    (method_name, enhanced_image)
                )

            # Save visual comparison for the first evaluation image
            if index == 0:

                filename = (
                    "comparison_without_denoising.png"
                    if condition == "Without Denoising"
                    else "comparison_with_denoising.png"
                )

                save_comparison(
                    comparison_images,
                    ground_truth,
                    output / filename
                )

        print(
            f"Processed {index + 1}/{len(image_pairs)}: "
            f"{low_path.name}",
            flush=True
        )

    # Save per-image results
    df = pd.DataFrame(rows)

    df.to_csv(
        output / "denoise_per_image_comparison.csv",
        index=False
    )

    # Calculate average metrics for both experiments
    metrics = ["psnr", "ssim", "mae", "mse", "ms"]

    summary = (
        df.groupby(["experiment", "method"])[metrics]
        .mean()
        .round(5)
    )

    summary.to_csv(
        output / "denoise_summary_comparison.csv"
    )

    print("\nFINAL COMPARISON:")
    print(summary)

    # Create separate comparison charts
    for metric in metrics:

        chart_data = summary[metric].unstack(
            level="experiment"
        )

        ax = chart_data.plot.bar(
            figsize=(11, 6),
            title=f"{metric.upper()} - With vs Without Denoising"
        )

        ax.set_ylabel(metric.upper())
        ax.set_xlabel("Enhancement Method")

        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        plt.savefig(
            output / f"denoise_{metric}_comparison.png",
            dpi=180
        )

        plt.close()

    print("\nEvaluation completed successfully!")
    print("New results saved in:", output.resolve())


if __name__ == "__main__":
    main()
