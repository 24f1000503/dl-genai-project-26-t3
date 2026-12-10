import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd

from inference import SurfaceGuardPredictor, CLASS_NAMES

st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="🔎",
    layout="wide",
)

st.title("SurfaceGuard AI")
st.subheader("Industrial Surface Defect Detection")
st.write(
    "Upload an industrial surface image to generate a pixel-wise "
    "segmentation prediction for four defect categories."
)

@st.cache_resource
def load_predictor():
    return SurfaceGuardPredictor()

try:
    predictor = load_predictor()
except Exception as exc:
    st.error("The model could not be loaded. Check the checkpoint and dependencies.")
    st.exception(exc)
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="The model preprocesses the uploaded image to 128 × 800 pixels.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        rgb = np.asarray(image)

        if st.button("Detect defects", type="primary"):
            with st.spinner("Running U-Net inference..."):
                result = predictor.predict(rgb)

            mask = result["mask"]
            resized = result["resized_image"]

            # Distinct colors for background and the four defect classes.
            palette = np.array([
                [0, 0, 0],        # Background
                [255, 70, 70],    # Defect A
                [50, 190, 255],   # Defect B
                [255, 190, 40],   # Defect C
                [70, 210, 120],   # Defect D
            ], dtype=np.uint8)

            color_mask = palette[mask]
            overlay = (
                0.60 * resized.astype(np.float32)
                + 0.40 * color_mask.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(resized, caption="Resized input image", use_container_width=True)
            with col2:
                st.image(color_mask, caption="Predicted segmentation mask", use_container_width=True)
            with col3:
                st.image(overlay, caption="Segmentation overlay", use_container_width=True)

            st.markdown("### Predicted defect pixels")
            table = pd.DataFrame([
                {"Defect class": name, "Predicted pixels": count}
                for name, count in result["counts"].items()
            ])
            st.dataframe(table, hide_index=True, use_container_width=True)

            if result["present"]:
                st.success("Predicted classes: " + ", ".join(result["present"]))
            else:
                st.info("No defect pixels were predicted.")

            mask_image = Image.fromarray(color_mask)
            from io import BytesIO
            buffer = BytesIO()
            mask_image.save(buffer, format="PNG")
            st.download_button(
                "Download predicted mask",
                data=buffer.getvalue(),
                file_name="surfaceguard_predicted_mask.png",
                mime="image/png",
            )

            st.caption(
                "Predictions are model outputs, not a certified industrial quality inspection."
            )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.info("Upload a JPG or PNG image to begin.")
