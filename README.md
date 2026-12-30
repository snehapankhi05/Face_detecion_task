# Real-Time Face Recognition Studio

An interactive **Streamlit** application and open-set benchmark comparing three face recognition pipelines across **6 real-world scenarios** (normal, lighting, crowded multi-face, angles/poses, partial occlusion, and low quality/blur), supporting both **uploaded videos** and a **live webcam feed** on CPU.

## Demo

https://github.com/user-attachments/assets/af2f2a2f-1cd1-4f25-bfeb-7517979a8c1d

## Models Compared

| Pipeline | Role | Embedding | Optimal Strategy & Thresh | Single-Face Bal. Acc | `03_crowded` (55 faces) | Latency (Colab) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`buffalo_l` (SCRFD + ArcFace)** | Detector + Recognizer | 512-D | `centroid` @ `0.36` | **99.24%** | **100.0%** | 29.3 ms e2e (Tesla T4 GPU) |
| **AdaFace IR-101** *(SCRFD crop)* | Recognizer only | 512-D | `max3` @ `0.36` | **99.43%** | **100.0%** | 16.2 ms embed-only (Tesla T4 GPU) |
| **YuNet + SFace** | Detector + Recognizer | 128-D | `max3` @ `0.41` | **91.32%** | **100.0%** | 53.8 ms e2e (CPU) |

*Evaluated on 452 test images (437 single-face: 262 known / 175 unknown; 15 crowded scenes: 55 faces) against a 15-identity gallery.*

### Key Takeaways
* **AdaFace IR-101** achieved the highest overall balanced accuracy (**99.43%**) and held up best on `06_low_quality` (**98.3%**), though it is heavy on CPU-only hardware.
* **`buffalo_l` (ArcFace)** is the fastest turnkey GPU pipeline (**29.3 ms**, ~34 FPS) with nearly identical accuracy (**99.24%**, 0% false accepts).
* **YuNet + SFace** is the best choice for **CPU/edge devices** and commercial use (MIT / Apache-2.0 licenses), running smoothly on a laptop CPU with a slight accuracy trade-off.

---

## Project Structure

```text
face_reco/
├── app.py                     # Streamlit UI (Model selector, Video upload, Live webcam)
├── requirements.txt           # CPU-only dependencies
├── .gitignore
├── README.md
├── .venv/                     # Local virtual environment (ignored by Git)
├── notebook/                  # Benchmark notebooks & evaluation notes
│   └── face_detecion_task.ipynb
├── models/                    # Local ONNX weights (ignored by Git)
│   ├── adaface_ir_101.onnx
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
└── results/
    └── gallery_embeddings.npz # 15 enrolled identities (~280 KB)