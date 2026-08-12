import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import cv2
import numpy as np
import time

st.set_page_config(page_title="Face Mask Detection", layout="wide")
st.title("😷 Face Mask Detection using YOLOv8")

# ---------------------------------------------------------
# Load model once (cached across reruns)
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()


# ---------------------------------------------------------
# Helper: run inference on a single frame/image (BGR numpy array)
# and return the annotated frame + a dict of class -> count
# ---------------------------------------------------------
def run_inference(frame_bgr, conf_threshold):
    results = model.predict(source=frame_bgr, conf=conf_threshold, verbose=False)
    annotated = results[0].plot()  # BGR annotated frame

    counts = {}
    for box in results[0].boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        counts[label] = counts.get(label, 0) + 1

    return annotated, counts, results[0]


def show_counts(counts):
    if not counts:
        st.error("No Face Detected")
        return
    cols = st.columns(len(counts))
    for i, (label, count) in enumerate(counts.items()):
        with cols[i]:
            if "without" in label.lower():
                st.warning(f"😐 {label}: {count}")
            elif "incorrect" in label.lower():
                st.info(f"⚠ {label}: {count}")
            else:
                st.success(f"😷 {label}: {count}")


# ---------------------------------------------------------
# Sidebar: input mode + settings
# ---------------------------------------------------------
st.sidebar.header("Settings")
mode = st.sidebar.radio(
    "Choose Input Source",
    ["🖼️ Image", "🎞️ Video", "📷 Webcam"],
)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Note: Webcam mode accesses the camera on the machine running "
    "this Streamlit app (not the viewer's browser if deployed remotely)."
)

# ===========================================================
# MODE 1: IMAGE
# ===========================================================
if mode == "🖼️ Image":
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        annotated, counts, _ = run_inference(frame_bgr, conf_threshold)

        with col2:
            st.image(annotated, channels="BGR", caption="Prediction", use_container_width=True)

        st.subheader("Detection Results")
        show_counts(counts)

# ===========================================================
# MODE 2: VIDEO
# ===========================================================
elif mode == "🎞️ Video":
    uploaded_video = st.file_uploader(
        "Upload a Video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_window = st.image([])
        progress_bar = st.progress(0)
        stats_placeholder = st.empty()
        stop_button = st.button("⏹ Stop")

        frame_idx = 0
        agg_counts = {}

        while cap.isOpened():
            if stop_button:
                break
            ret, frame = cap.read()
            if not ret:
                break

            annotated, counts, _ = run_inference(frame, conf_threshold)
            for label, c in counts.items():
                agg_counts[label] = agg_counts.get(label, 0) + c

            frame_window.image(annotated, channels="BGR")

            frame_idx += 1
            if total_frames:
                progress_bar.progress(min(frame_idx / total_frames, 1.0))

            with stats_placeholder.container():
                st.write(f"Frame {frame_idx}/{total_frames}")
                show_counts(counts)

            time.sleep(max(0, (1.0 / fps) - 0.01))

        cap.release()
        st.success("Video processing complete.")
        st.subheader("Total Detections Across Video")
        show_counts(agg_counts)

# ===========================================================
# MODE 3: WEBCAM (live, local machine camera)
# ===========================================================
elif mode == "📷 Webcam":
    st.info("Click **Start** to open your webcam. Click **Stop** to end the stream.")

    col_a, col_b = st.columns(2)
    start = col_a.button("▶ Start Webcam")
    stop = col_b.button("⏹ Stop Webcam")

    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False

    if start:
        st.session_state.webcam_running = True
    if stop:
        st.session_state.webcam_running = False

    frame_window = st.image([])
    stats_placeholder = st.empty()

    if st.session_state.webcam_running:
        cap = cv2.VideoCapture(0)  # 0 = default system webcam

        if not cap.isOpened():
            st.error("Could not access webcam. Check camera permissions/connection.")
            st.session_state.webcam_running = False
        else:
            while st.session_state.webcam_running:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read frame from webcam.")
                    break

                annotated, counts, _ = run_inference(frame, conf_threshold)
                frame_window.image(annotated, channels="BGR")

                with stats_placeholder.container():
                    show_counts(counts)

                # Allows Streamlit to process the Stop button click
                if stop:
                    st.session_state.webcam_running = False
                    break

            cap.release()
    else:
        st.write("Webcam is stopped.")