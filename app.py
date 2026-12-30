import os
import time
import tempfile
import av
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from insightface.app import FaceAnalysis
from insightface.utils import face_align

st.set_page_config(page_title="Real-Time Face Recognition Studio (CPU)", layout="wide")

MODELS_DIR = "models"
GALLERY_NPZ = os.path.join("results", "gallery_embeddings.npz")
ADAFACE_PATH = os.path.join(MODELS_DIR, "adaface_ir_101.onnx")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

MODEL_OPTIONS = {
    "YuNet + SFace (Fastest on CPU)": {"key": "sface", "default_thresh": 0.41},
    "buffalo_l (ArcFace, CPU)": {"key": "arcface", "default_thresh": 0.36},
    "AdaFace IR-101 (SCRFD crop, CPU)": {"key": "adaface", "default_thresh": 0.36},
}


def l2_norm(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


@st.cache_resource
def load_gallery():
    data = np.load(GALLERY_NPZ, allow_pickle=False)
    return {
        "identities": [str(x) for x in data["identities"]],
        "arcface": data["arcface_centroids"],
        "adaface": data["adaface_templates"],
        "sface": data["sface_templates"],
    }


@st.cache_resource
def load_buffalo_cpu():
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(320, 320))
    return app


@st.cache_resource
def load_adaface_cpu():
    sess = ort.InferenceSession(ADAFACE_PATH, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name


@st.cache_resource
def load_yunet_sface():
    yunet = cv2.FaceDetectorYN.create(
        model=YUNET_PATH,
        config="",
        input_size=(320, 320),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )
    sface = cv2.FaceRecognizerSF.create(model=SFACE_PATH, config="")
    return yunet, sface


def match_embedding(emb: np.ndarray, model_key: str, gallery: dict, thresh: float):
    identities = gallery["identities"]
    ref = gallery[model_key]
    sims = (ref @ emb) if ref.ndim == 2 else (ref @ emb).max(axis=1)
    idx = int(np.argmax(sims))
    score = float(sims[idx])
    return (identities[idx] if score >= thresh else "Unknown"), score


def run_frame(frame_bgr: np.ndarray, model_key: str, thresh: float, gallery: dict):
    out = frame_bgr.copy()
    results = []

    if model_key in ("arcface", "adaface"):
        app = load_buffalo_cpu()
        faces = app.get(frame_bgr)
        ada_sess, ada_in = load_adaface_cpu() if model_key == "adaface" else (None, None)

        for f in faces:
            x1, y1, x2, y2 = f.bbox.astype(int)
            if model_key == "arcface":
                emb = l2_norm(f.normed_embedding)
            else:
                crop = face_align.norm_crop(frame_bgr, landmark=f.kps, image_size=112)
                blob = (crop.astype(np.float32) - 127.5) / 127.5
                blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[np.newaxis, ...])
                emb = l2_norm(ada_sess.run(None, {ada_in: blob})[0][0])

            name, score = match_embedding(emb, model_key, gallery, thresh)
            results.append((x1, y1, x2, y2, name, score))
    else:
        yunet, sface = load_yunet_sface()
        h, w = frame_bgr.shape[:2]
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(frame_bgr)
        if faces is not None:
            for fr in faces:
                x, y, bw, bh = [int(v) for v in fr[:4]]
                aligned = sface.alignCrop(frame_bgr, fr)
                emb = l2_norm(sface.feature(aligned)[0])
                name, score = match_embedding(emb, "sface", gallery, thresh)
                results.append((x, y, x + bw, y + bh, name, score))

    for x1, y1, x2, y2, name, score in results:
        color = (0, 200, 80) if name != "Unknown" else (0, 60, 230)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{name} ({score:.2f})"
        cv2.rectangle(out, (x1, max(0, y1 - 24)), (x1 + len(label) * 9 + 10, y1), color, -1)
        cv2.putText(
            out, label, (x1 + 5, max(16, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return out, results


st.title("Real-Time Face Recognition Studio")
st.caption("CPU-ready comparison of YuNet + SFace, buffalo_l (ArcFace), and AdaFace IR-101.")

missing = [p for p in [GALLERY_NPZ, ADAFACE_PATH, YUNET_PATH, SFACE_PATH] if not os.path.exists(p)]
if missing:
    st.error("Missing required files:\n" + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

gallery = load_gallery()

with st.sidebar:
    st.header("Model Settings")
    model_choice = st.selectbox("Select Model Pipeline", list(MODEL_OPTIONS.keys()))
    model_key = MODEL_OPTIONS[model_choice]["key"]
    default_t = MODEL_OPTIONS[model_choice]["default_thresh"]

    thresh = st.slider("Cosine Similarity Threshold", 0.15, 0.80, default_t, 0.01)
    frame_skip = st.slider("Process Every N-th Frame (Video)", 1, 6, 3)
    st.divider()
    st.markdown(f"**Enrolled Gallery:** {len(gallery['identities'])} identities")

tab_video, tab_live = st.tabs(["Upload Video", "Live Webcam"])

with tab_video:
    uploaded = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is not None:
        t_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        t_in.write(uploaded.read())
        t_in.close()

        if st.button("Run Recognition on Video", type="primary"):
            cap = cv2.VideoCapture(t_in.name)
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            t_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            writer = cv2.VideoWriter(t_out.name, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

            st_frame = st.empty()
            progress = st.progress(0.0)
            c1, c2 = st.columns(2)
            fps_box, det_box = c1.empty(), c2.empty()

            idx = 0
            last_drawn, last_results = None, []
            t_start = time.perf_counter()

            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % frame_skip == 0 or last_drawn is None:
                    last_drawn, last_results = run_frame(frame, model_key, thresh, gallery)
                writer.write(last_drawn)

                eff_fps = (idx + 1) / max(time.perf_counter() - t_start, 1e-6)
                st_frame.image(cv2.cvtColor(last_drawn, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                fps_box.metric("Processing FPS", f"{eff_fps:.1f}")
                det_box.metric("Faces in Frame", len(last_results))
                progress.progress(min((idx + 1) / total_frames, 1.0))
                idx += 1

            cap.release()
            writer.release()
            st.success(f"Done! Processed {idx} frames using {model_choice}.")
            with open(t_out.name, "rb") as f:
                st.download_button(
                    "Download Annotated Video",
                    f.read(),
                    file_name=f"recognized_{model_key}.mp4",
                    mime="video/mp4",
                )

with tab_live:
    st.info("Click **START** and allow camera permission in your browser. Use **YuNet + SFace** for smoothest CPU FPS.")

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        annotated, _ = run_frame(img_bgr, model_key, thresh, gallery)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key=f"live-{model_key}",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )