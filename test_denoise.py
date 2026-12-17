
import cv2
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"
RESULTS.mkdir(exist_ok=True)

folder = BASE_DIR / "datasets" / "LOL" / "eval15" / "low"
image_path = sorted(folder.glob("*.png"))[0]

rgb = np.array(Image.open(image_path).convert("RGB"))

images = [("Original", rgb)]

for h in [3, 5, 7]:
    denoised = cv2.fastNlMeansDenoisingColored(
        rgb, None,
        h=h,
        hColor=h,
        templateWindowSize=7,
        searchWindowSize=21
    )
    images.append((f"Denoised h={h}", denoised))

width, height = 600, 400
comparison = Image.new("RGB", (width * 2, (height + 40) * 2), "white")
draw = ImageDraw.Draw(comparison)

positions = [
    (0, 0), (width, 0),
    (0, height + 40), (width, height + 40)
]

for (label, image), (x, y) in zip(images, positions):
    comparison.paste(Image.fromarray(image), (x, y + 40))
    draw.text((x + 10, y + 10), label, fill="black")

comparison.save(RESULTS / "denoise_strength_comparison.png")
print("Comparison saved successfully!")
