# Real-Time rPPG Heart Rate Estimator

A real-time, contactless remote photoplethysmography (rPPG) application that estimates heart rate (BPM) from a webcam feed using MediaPipe facial landmarks, the Plane-Orthogonal-to-Skin (POS) algorithm, and Signal-to-Noise Ratio (SNR) weighted multi-ROI fusion.

## How It Works

Light from an ambient or external source hits skin and blood vessels beneath the surface, and subtle blood-volume pulses modulate reflected light intensity over time. The script captures those subtle color variations from tracked facial regions, isolates the pulse band with POS projection and bandpass filtering, and fuses regions according to spectral SNR.

The below diagram shows what is happening.
<Image src="https://www.researchgate.net/publication/319288706/figure/fig2/AS:544487346630656@1506827307423/Photoplethysmography-PPG-principle-by-smartphone.png"  caption="rPPG optical and signal pipeline" />

---


## Features

- **Multi-ROI Facial Tracking**: Uses MediaPipe Face Landmarker to track three high-perfusion facial regions (Forehead, Left Cheek, Right Cheek) while masking out specular glare and deep shadows.
- **POS Signal Extraction**: Applies linear detrending, RGB normalization, Plane-Orthogonal-to-Skin (POS) projection, and a 3rd-order Butterworth bandpass filter (`45–120 BPM`).
- **SNR-Weighted Fusion**: Dynamically weights each facial region's pulse signal and FFT power spectrum based on its real-time spectral SNR.

## Prerequisites

- Python 3.9+
- Webcam (default index `1` in `cv2.VideoCapture(1)` — change to `0` for built-in laptop cameras)
- MediaPipe Face Landmarker model file (`face_landmarker.task`) in the project root directory

## Installation

1. **Install dependencies:**
   ```bash
   pip install opencv-python matplotlib mediapipe numpy scipy
   ```
2. **Download the MediaPipe Face Landmarker model:**
    Download face_landmarker.task from the MediaPipe Face Landmarker documentation and place it in the same directory as the script:
    ```bash
    curl -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
    ```

## Usage
Run the script:
```bash
python main.py
```
- Sit in a well-lit environment facing the camera and remain relatively still.
- Wait 6 seconds for initial buffer calibration.
- Press `q` to quit.

## Configuration
Key parameters at the top of the script can be tuned as needed:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `WINDOW_SECONDS` | `12` | Rolling sliding window duration (seconds) |
| `TARGET_FS` | `30.0` | Resampled target sampling rate (Hz) |
| `MIN_BPM` / `MAX_BPM` | `45` / `120` | Bandpass filter and physiological BPM bounds |
| `PATCH_RADIUS` | `10` | Half-width (pixels) of each sampled skin patch |
| `cv2.VideoCapture(1)` | `1` | Camera device index (0 for primary webcam) |