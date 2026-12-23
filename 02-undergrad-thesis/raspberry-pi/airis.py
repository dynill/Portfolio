"""
aIris: real-time obstacle detection for visually impaired users (Raspberry Pi 4B).

Reads live video from the Pi camera, runs the trained YOLO11 model on every
frame, and speaks warnings such as "There's a car on your left" through
espeak (text-to-speech), which plays in the user's earpiece.

Needs: ultralytics, opencv-python, numpy, picamera2, and the espeak tool.
Put the trained weights (yolo11n.pt) in the same folder as this script, then run:
    python3 airis.py
Press Ctrl+C to stop.
"""

import os
import sys
import time
import threading
from queue import Queue
import subprocess

import cv2
import numpy as np
from ultralytics import YOLO
from picamera2 import Picamera2

# === Config Parameters ===
model_path = 'yolo11n.pt'
min_thresh = 0.6
resW, resH = 480, 360
detection_cooldown = 1.5

left_boundary = resW // 3
right_boundary = (resW * 2) // 3

# === Espeak TTS System ===
tts_queue = Queue(maxsize=5)

def speak_espeak(text):
    try:
        subprocess.Popen(['espeak', '-s', '175', '-a', '80', text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def tts_worker():
    while True:
        text = tts_queue.get()
        if text is None:
            break
        speak_espeak(text)
        tts_queue.task_done()

def speak_async(text):
    try:
        tts_queue.put_nowait(text)
    except:
        pass

# === Load model and camera ===
if not os.path.exists(model_path):
    print('ERROR: Model path is invalid or model was not found.')
    sys.exit()

model = YOLO(model_path, task='detect')
labels = model.names

cam = Picamera2()
config = cam.create_video_configuration(
    main={"format": 'XRGB8888', "size": (resW, resH)},
    controls={"FrameRate": 30}
)
cam.configure(config)
cam.start()

# Start background TTS thread
tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

# Performance metrics
frame_times = []
inference_times = []
avg_frame_rate = 0
avg_inference_time = 0
last_detections = {}
frame_count = 0
intro = f"Iris activated"

print("Running YOLO headless detection (press Ctrl+C to stop)...")
speak_espeak(intro)

try:
    while True:
        t_infer_start = time.perf_counter()
        frame = cv2.cvtColor(cam.capture_array(), cv2.COLOR_BGRA2RGB)
        frame_count += 1

        results = model.predict(frame, verbose=False)
        t_infer_end = time.perf_counter()
        inference_time = (t_infer_end - t_infer_start) * 1000  # ms
        inference_times.append(inference_time)

        detections = results[0].boxes
        current_time = time.time()

        if detections is not None and len(detections) > 0:
            for i in range(len(detections)):
                xyxy = detections[i].xyxy.cpu().numpy().squeeze().astype(int)
                xmin, ymin, xmax, ymax = xyxy
                cx = (xmin + xmax) >> 1

                classidx = int(detections[i].cls.item())
                classname = labels[classidx]
                conf = detections[i].conf.item()

                if conf > min_thresh:
                    if cx < left_boundary:
                        region = 'left'
                    elif cx < right_boundary:
                        region = 'front'
                    else:
                        region = 'right'

                    detection_key = f"{classname}_{region}"
                    if (detection_key not in last_detections or 
                        current_time - last_detections[detection_key] > detection_cooldown):

                        message = f"There's a {classname} on your {region}"
                        print(f"[{conf:.2f}] {message}")
                        speak_async(message)
                        last_detections[detection_key] = current_time

        t_end = time.perf_counter()
        frame_time = t_end - t_infer_start
        frame_times.append(frame_time)

        if len(frame_times) > 10:
            frame_times.pop(0)
        if len(inference_times) > 10:
            inference_times.pop(0)

        if len(frame_times) > 1:
            avg_frame_rate = 1.0 / np.mean(frame_times)
        if len(inference_times) > 1:
            avg_inference_time = np.mean(inference_times)

        if frame_count % 10 == 0:
            print(f"FPS: {avg_frame_rate:.2f} | Inference: {avg_inference_time:.1f}ms")

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    print('\nShutting down...')
    print(f'Total Frames: {frame_count}')
    print(f'Final Avg FPS: {avg_frame_rate:.2f}')
    print(f'Final Avg Inference: {avg_inference_time:.1f}ms')
    tts_queue.put(None)
    cam.stop()
    print('Cleanup complete.')
