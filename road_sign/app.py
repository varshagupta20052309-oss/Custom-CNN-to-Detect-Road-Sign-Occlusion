from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from road_sign.class_names import CLASS_NAMES
from road_sign.data import IMAGE_SIZE
from road_sign.model import MultiTaskCNN

MODEL_PATH = Path("artifacts/gtsrb_multitask.pt")


@st.cache_resource
def load_model(model_path: str) -> tuple[MultiTaskCNN, torch.device]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found at {path}. Train it first with "
            "`python -m road_sign.train`."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("num_classes") != len(CLASS_NAMES):
        raise ValueError(f"{path} is not a compatible 43-class GTSRB model.")
    model = MultiTaskCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, device


def preprocess_image(image: Image.Image) -> torch.Tensor:
    resized = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    array = torch.from_numpy(
        np.asarray(resized, dtype=np.float32).transpose(2, 0, 1).copy()
    )
    return array.div_(127.5).sub_(1.0).unsqueeze(0)


def main() -> None:
    st.set_page_config(page_title="Road Sign Occlusion Detector", page_icon="🚦")
    st.title("Road sign & occlusion detector")
    st.write(
        "Upload a traffic-sign image to predict its GTSRB category and whether "
        "the sign is occluded."
    )
    uploaded = st.file_uploader("Choose an image", type=("jpg", "jpeg", "png", "ppm"))
    if uploaded is None:
        st.info("Upload a clear or partially covered traffic-sign image to begin.")
        return

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    try:
        model, device = load_model(str(MODEL_PATH))
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    with torch.inference_mode():
        class_logits, occlusion_logit = model(preprocess_image(image).to(device))
        class_probabilities = class_logits.softmax(dim=1)[0]
        class_confidence, class_index = class_probabilities.max(dim=0)
        occlusion_confidence = occlusion_logit.sigmoid().item()

    st.subheader(CLASS_NAMES[class_index.item()])
    st.metric("Traffic-sign confidence", f"{class_confidence.item():.1%}")
    if occlusion_confidence >= 0.5:
        st.error(f"Occluded — confidence {occlusion_confidence:.1%}")
    else:
        st.success(f"Not occluded — confidence {1 - occlusion_confidence:.1%}")
    with st.expander("Model details"):
        st.write(f"Occlusion probability: {occlusion_confidence:.1%}")
        st.write(f"Model: `{MODEL_PATH}`")


if __name__ == "__main__":
    main()
