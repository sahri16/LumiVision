
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch

from models import build
from traditional import enhance
from evaluate import predict

st.set_page_config(page_title="LumiVision", layout="wide")

st.title("LumiVision | Low-Light Image Enhancement")
st.write("Enhance low-light images using traditional and deep learning methods.")

methods = [
    "Histogram",
    "CLAHE",
    "Gamma",
    "Retinex"
] + [
    m for m in ["cnn", "unet"]
    if Path(f"checkpoints/{m}.pt").exists()
]

method = st.sidebar.selectbox("Enhancement method", methods)

denoise_enabled = st.sidebar.checkbox(
    "Enable noise reduction",
    value=False
)

denoise_strength = 5

if denoise_enabled:
    denoise_strength = st.sidebar.slider(
        "Noise reduction strength",
        min_value=1,
        max_value=10,
        value=5
    )

file = st.file_uploader(
    "Upload a low-light image",
    type=["jpg", "jpeg", "png"]
)

if file:
    im = Image.open(file).convert("RGB")
    im.thumbnail((1280, 1280))
    original = np.array(im)

    processed = original.copy()

    if denoise_enabled:
        processed = cv2.fastNlMeansDenoisingColored(
            processed,
            None,
            h=denoise_strength,
            hColor=denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21
        )

    if method in ["cnn", "unet"]:
        model = build(method)
        model.load_state_dict(
            torch.load(
                f"checkpoints/{method}.pt",
                map_location="cpu",
                weights_only=True
            )
        )
        model.eval()
        output = predict(model, processed)
    else:
        output = enhance(processed, method)

    col1, col2 = st.columns(2)

    col1.image(original, caption="Original Input", use_container_width=True)
    col2.image(output, caption=f"Enhanced: {method}", use_container_width=True)

    buf = io.BytesIO()
    Image.fromarray(output).save(buf, format="PNG")

    st.download_button(
        "Download enhanced image",
        buf.getvalue(),
        "lumivision_enhanced.png",
        "image/png"
    )
