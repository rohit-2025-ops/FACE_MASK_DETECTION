# 😷 Face Mask Detection using YOLOv8

<div align="center">

### 🚨 Real-Time AI-Based Face Mask Detection System

Detect whether a person is wearing a **mask**, **not wearing a mask**, or **wearing a mask incorrectly** using **YOLOv8 + OpenCV + Streamlit**.

<br>

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)
![GitHub](https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github)

</div>

---

## 📌 About The Project

**Face Mask Detection** is a computer vision project designed to detect face-mask usage from images and video streams.

The system uses a **YOLOv8 object detection model** to identify faces and classify mask usage in real time.

The project provides an interactive **Streamlit web application**, making it easy to test the trained model without requiring a complex command-line interface.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **YOLOv8 Detection** | Fast and accurate object detection |
| 😷 **Mask Detection** | Detects people wearing masks |
| 🚫 **No Mask Detection** | Identifies people without masks |
| ⚠️ **Incorrect Mask Detection** | Detects improperly worn masks |
| 📷 **Image Detection** | Upload images for prediction |
| 🎥 **Video Detection** | Process video input |
| 🖥️ **Streamlit UI** | Interactive web interface |
| 📦 **Easy Installation** | Simple Python setup |

---

# 🏗️ Project Architecture

```text
                    ┌─────────────────────┐
                    │      User Input     │
                    │                     │
                    │  📷 Image / 🎥 Video │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      Streamlit      │
                    │      Interface      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      YOLOv8         │
                    │   Object Detection  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Face Mask Detection │
                    │                     │
                    │ 😷 Mask             │
                    │ 🚫 No Mask          │
                    │ ⚠️ Incorrect Mask   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Detection Results   │
                    │                     │
                    │ Bounding Boxes      │
                    │ Class Labels        │
                    │ Confidence Scores   │
                    └─────────────────────┘
