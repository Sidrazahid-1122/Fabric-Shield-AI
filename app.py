
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from collections import Counter
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "runs" / "detect" / "runs" / "fabric_shield-2" / "weights" / "best.pt"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="Fabric Shield AI",
    page_icon="🧵",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 38px;
    font-weight: bold;
    color: #17365D;
}
.subtitle {
    color: #607080;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

# Header
st.markdown('<p class="title">🧵 Fabric Shield AI</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">AI Powered Fabric Defect Detection System</p>',
    unsafe_allow_html=True
)

st.divider()

# Check model
if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.info("Please check your best.pt model location.")
    st.stop()

try:
    model = load_model()
    st.success("YOLOv11 Model Loaded Successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# Sidebar
st.sidebar.title("Fabric Shield AI")
st.sidebar.write("Upload a fabric image to detect defects.")
confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

# Image upload
st.subheader("Upload Fabric Image")

uploaded_file = st.file_uploader(
    "Choose a fabric image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("🔍 Detect Fabric Defects", type="primary"):
        with st.spinner("Analyzing fabric image..."):

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            # Convert detected image from BGR to RGB
            detected_image = result.plot()
            detected_image = detected_image[:, :, ::-1]

            with col2:
                st.subheader("Detection Result")
                st.image(
                    detected_image,
                    use_container_width=True
                )

            # Collect detection information
            detections = []

            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    class_name = result.names[class_id]

                    detections.append({
                        "Defect": class_name,
                        "Confidence": round(score * 100, 2)
                    })

            st.divider()
            st.subheader("Detection Summary")

            if detections:
                counts = Counter(
                    item["Defect"] for item in detections
                )

                c1, c2 = st.columns(2)
                c1.metric("Total Defects", len(detections))
                c2.metric("Defect Classes", len(counts))

                st.subheader("Detected Defects")

                df = pd.DataFrame(detections)
                st.dataframe(df, use_container_width=True)

                st.subheader("Defect Counts")
                count_df = pd.DataFrame(
                    counts.items(),
                    columns=["Defect", "Count"]
                )
                st.bar_chart(
                    count_df.set_index("Defect")
                )

                # Save detected image
                output_path = OUTPUT_DIR / "latest_detection.jpg"
                Image.fromarray(detected_image).save(output_path)

                st.success("Detection completed successfully!")

                st.download_button(
                    "Download Detection Report (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="fabric_defect_report.csv",
                    mime="text/csv"
                )

                st.download_button(
                    "Download Detected Image",
                    data=output_path.read_bytes(),
                    file_name="fabric_detection.jpg",
                    mime="image/jpeg"
                )

            else:
                st.info("No fabric defects detected in this image.")

st.divider()
st.caption("Fabric Shield AI | YOLOv11 Object Detection")
