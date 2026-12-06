import time
from collections import deque

import cv2
import matplotlib
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.signal import butter, detrend, filtfilt

matplotlib.use("Agg")
ROI_LANDMARKS = {
    "Forehead": 151,
    "Right Cheek": 50,
    "Left Cheek": 280,
}
ROI_COLORS = {
    "Forehead": "#1f77b4",
    "Right Cheek": "#ff7f0e",
    "Left Cheek": "#2ca02c",
}

PATCH_RADIUS = 10
WINDOW_SECONDS = 12
TARGET_FS = 30.0
MIN_BPM, MAX_BPM = 45, 120
DASHBOARD_HEIGHT = 720
max_samples = int(WINDOW_SECONDS * 45)
timestamps = deque(maxlen=max_samples)
roi_rgb_buffers = {name: deque(maxlen=max_samples) for name in ROI_LANDMARKS}
bpm_history = deque(maxlen=60)
bpm_time_history = deque(maxlen=60)


def extract_clean_patch_rgb(rgb_frame, cx, cy, radius):
    """Extract mean RGB while masking out deep shadows and specular glare."""
    h, w, _ = rgb_frame.shape
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = rgb_frame[y1:y2, x1:x2].reshape(-1, 3).astype(np.float64)

    brightness = patch.mean(axis=1)
    valid_mask = (brightness > 25) & (brightness < 245)
    if np.sum(valid_mask) >= 10:
        return patch[valid_mask].mean(axis=0)
    return patch.mean(axis=0)


def process_single_roi(times, rgb_vals, fs, b_filt, a_filt):
    """Compute POS pulse waveform, FFT spectrum, and spectral SNR for one ROI."""
    t_uniform = np.arange(times[0], times[-1], 1.0 / fs)
    rgb_uniform = np.column_stack(
        [np.interp(t_uniform, times, rgb_vals[:, c]) for c in range(3)]
    )

    rgb_detrended = detrend(rgb_uniform, axis=0, type="linear")
    rgb_mean = np.mean(rgb_uniform, axis=0, keepdims=True) + 1e-8
    rgb_norm = (rgb_detrended + rgb_mean) / rgb_mean
    r, g, b = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]
    s1 = g - b
    s2 = g + b - 2.0 * r
    alpha = np.std(s1) / (np.std(s2) + 1e-8)
    pos_signal = s1 + alpha * s2
    filtered = filtfilt(b_filt, a_filt, pos_signal)
    filtered = (filtered - np.mean(filtered)) / (np.std(filtered) + 1e-8)
    n_fft = max(2048, len(filtered) * 4)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fft_power = np.abs(np.fft.rfft(
        filtered * np.hanning(len(filtered)), n=n_fft)) ** 2

    valid_band = (freqs >= MIN_BPM / 60.0) & (freqs <= MAX_BPM / 60.0)
    band_freqs = freqs[valid_band]
    band_power = fft_power[valid_band]

    peak_idx = np.argmax(band_power)
    peak_freq = band_freqs[peak_idx]

    signal_mask = np.abs(band_freqs - peak_freq) <= 0.15
    sig_power = np.sum(band_power[signal_mask])
    noise_power = np.sum(band_power[~signal_mask]) + 1e-8
    snr_db = 10.0 * np.log10(sig_power / noise_power)

    return t_uniform - t_uniform[-1], filtered, band_freqs * 60.0, band_power, snr_db


def render_plot_to_bgr(fig):
    """Convert a Matplotlib figure into an OpenCV BGR image array."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


nyq = 0.5 * TARGET_FS
B_FILT, A_FILT = butter(  # type: ignore
    3, [MIN_BPM / 60.0 / nyq, MAX_BPM / 60.0 / nyq], btype="band")
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
fig, axes = plt.subplots(2, 2, figsize=(
    9.6, DASHBOARD_HEIGHT / 100.0), dpi=100)
ax_raw, ax_wave = axes[0, 0], axes[0, 1]
ax_fft, ax_trend = axes[1, 0], axes[1, 1]
raw_lines = {}
for name, color in ROI_COLORS.items():
    (line,) = ax_raw.plot([], [], color=color, lw=1.1, label=name)
    raw_lines[name] = line
ax_raw.set_title("Detrended Green Channel (Lighting Check)", fontsize=10)
ax_raw.set_xlabel("Time (s)", fontsize=8)
ax_raw.set_ylabel("Normalized Delta", fontsize=8)
ax_raw.set_xlim(-WINDOW_SECONDS, 0)
ax_raw.legend(loc="upper right", fontsize=7)
ax_raw.grid(True, alpha=0.3)
(fused_wave_line,) = ax_wave.plot(
    [], [], color="crimson", lw=1.6, label="SNR-Fused Pulse")
ax_wave.set_title("Fused POS Pulse Waveform", fontsize=10)
ax_wave.set_xlabel("Time (s)", fontsize=8)
ax_wave.set_ylabel("Z-Score Amplitude", fontsize=8)
ax_wave.set_xlim(-WINDOW_SECONDS, 0)
ax_wave.set_ylim(-3.5, 3.5)
ax_wave.grid(True, alpha=0.3)
fft_lines = {}
for name, color in ROI_COLORS.items():
    (line,) = ax_fft.plot([], [], color=color, lw=1.1, alpha=0.75, label=name)
    fft_lines[name] = line
(fused_fft_line,) = ax_fft.plot(
    [], [], color="black", lw=1.8, label="Weighted Spectrum")
peak_vline = ax_fft.axvline(
    70, color="crimson", linestyle="--", lw=1.2, label="Detected BPM")
ax_fft.set_title("Frequency Spectrum (FFT) & Region SNR", fontsize=10)
ax_fft.set_xlabel("Heart Rate (BPM)", fontsize=8)
ax_fft.set_ylabel("Normalized Power", fontsize=8)
ax_fft.set_xlim(MIN_BPM, MAX_BPM)
ax_fft.set_ylim(0, 1.15)
ax_fft.legend(loc="upper right", fontsize=7)
ax_fft.grid(True, alpha=0.3)
(bpm_trend_line,) = ax_trend.plot(
    [], [], color="purple", marker="o", markersize=3, lw=1.5)
ax_trend.set_title("Estimated Pulse Over Time", fontsize=10)
ax_trend.set_xlabel("Elapsed Session Time (s)", fontsize=8)
ax_trend.set_ylabel("BPM", fontsize=8)
ax_trend.set_ylim(MIN_BPM, MAX_BPM)
ax_trend.grid(True, alpha=0.3)

plt.tight_layout()
cached_plot_bgr = render_plot_to_bgr(fig)
cap = cv2.VideoCapture(1)
start_time = time.monotonic()
frame_idx = 0
smoothed_bpm = None
latest_snr = {}
latest_weights = {}

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        clean_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        display_frame = frame.copy()
        h, w, _ = clean_rgb.shape

        now = time.monotonic()
        timestamp_ms = int((now - start_time) * 1000)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=clean_rgb)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.face_landmarks:
            face = result.face_landmarks[0]
            timestamps.append(now)

            for name, idx in ROI_LANDMARKS.items():
                lm = face[idx]
                px = min(max(int(lm.x * w), PATCH_RADIUS),
                         w - PATCH_RADIUS - 1)
                py = min(max(int(lm.y * h), PATCH_RADIUS),
                         h - PATCH_RADIUS - 1)

                mean_rgb = extract_clean_patch_rgb(
                    clean_rgb, px, py, PATCH_RADIUS)
                roi_rgb_buffers[name].append(mean_rgb)

                cv2.rectangle(
                    display_frame,
                    (px - PATCH_RADIUS, py - PATCH_RADIUS),
                    (px + PATCH_RADIUS, py + PATCH_RADIUS),
                    (0, 255, 0),
                    1,
                )

            while timestamps and (now - timestamps[0]) > WINDOW_SECONDS:
                timestamps.popleft()
                for name in ROI_LANDMARKS:
                    roi_rgb_buffers[name].popleft()
            frame_idx += 1
            if frame_idx % 6 == 0 and (now - timestamps[0]) >= 6.0:
                t_arr = np.array(timestamps)
                roi_results = {}

                for name in ROI_LANDMARKS:
                    rgb_arr = np.array(roi_rgb_buffers[name])
                    t_rel, wave, bpm_axis, power, snr_db = process_single_roi(
                        t_arr, rgb_arr, TARGET_FS, B_FILT, A_FILT
                    )
                    roi_results[name] = (t_rel, wave, bpm_axis, power, snr_db)
                    latest_snr[name] = snr_db

                weights = {
                    name: max(10.0 ** (res[4] / 10.0), 0.01)
                    for name, res in roi_results.items()
                }
                total_w = sum(weights.values())
                latest_weights = {
                    name: w_val / total_w for name, w_val in weights.items()
                }

                fused_wave = sum(
                    latest_weights[name] * roi_results[name][1]
                    for name in ROI_LANDMARKS
                )
                fused_power = sum(
                    latest_weights[name]
                    * (roi_results[name][3] / (np.max(roi_results[name][3]) + 1e-8))
                    for name in ROI_LANDMARKS
                )
                bpm_axis = next(iter(roi_results.values()))[2]
                raw_bpm = bpm_axis[np.argmax(fused_power)]

                smoothed_bpm = (
                    raw_bpm
                    if smoothed_bpm is None
                    else (0.7 * smoothed_bpm + 0.3 * raw_bpm)
                )
                bpm_history.append(smoothed_bpm)
                bpm_time_history.append(now - start_time)
                y_max_raw = 0.005
                for name in ROI_LANDMARKS:
                    rgb_arr = np.array(roi_rgb_buffers[name])
                    g_norm = detrend(rgb_arr[:, 1]) / \
                        (np.mean(rgb_arr[:, 1]) + 1e-8)
                    raw_lines[name].set_data(t_arr - t_arr[-1], g_norm)
                    y_max_raw = max(y_max_raw, np.max(np.abs(g_norm)) * 1.2)
                ax_raw.set_ylim(-y_max_raw, y_max_raw)
                t_rel = next(iter(roi_results.values()))[0]
                fused_wave_line.set_data(t_rel, fused_wave)
                legend_labels = []
                for name in ROI_LANDMARKS:
                    _, _, b_ax, pwr, snr_db = roi_results[name]
                    fft_lines[name].set_data(b_ax, pwr / (np.max(pwr) + 1e-8))
                    legend_labels.append(
                        f"{name} ({snr_db:+.1f} dB, {latest_weights[name]:.0%})"
                    )
                fused_fft_line.set_data(
                    bpm_axis, fused_power / (np.max(fused_power) + 1e-8)
                )
                peak_vline.set_xdata([smoothed_bpm, smoothed_bpm])
                ax_fft.legend(
                    [fft_lines[n] for n in ROI_LANDMARKS] + [fused_fft_line],
                    legend_labels + [f"Peak: {smoothed_bpm:.1f} BPM"],
                    loc="upper right",
                    fontsize=6.5,
                )
                bpm_trend_line.set_data(bpm_time_history, bpm_history)
                if len(bpm_time_history) > 1:
                    ax_trend.set_xlim(
                        bpm_time_history[0], bpm_time_history[-1] + 1)
                cached_plot_bgr = render_plot_to_bgr(fig)
        for idx_r, name in enumerate(ROI_LANDMARKS):
            if name in latest_snr:
                snr_val = latest_snr[name]
                w_val = latest_weights[name]
                badge_color = (0, 255, 0) if snr_val > 0 else (0, 140, 255)
                cv2.putText(
                    display_frame,
                    f"{name}: SNR {snr_val:+.1f} dB ({w_val:.0%})",
                    (15, 70 + idx_r * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    badge_color,
                    2,
                )
        if smoothed_bpm is not None:
            status = f"Pulse: {smoothed_bpm:.1f} BPM"
            color = (0, 255, 0)
        else:
            elapsed = min(now - timestamps[0], 6.0) if timestamps else 0.0
            status = f"Calibrating... {elapsed:.1f}/6.0s"
            color = (0, 200, 255)
        cv2.putText(
            display_frame, status, (15,
                                    35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2
        )
        aspect_ratio = w / h
        video_resized = cv2.resize(
            display_frame, (int(DASHBOARD_HEIGHT * aspect_ratio),
                            DASHBOARD_HEIGHT)
        )
        combined_dashboard = np.hstack((video_resized, cached_plot_bgr))

        cv2.imshow("Heartrate Estimator", combined_dashboard)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
plt.close(fig)
