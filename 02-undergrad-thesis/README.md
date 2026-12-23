# aIris: A Wearable Outdoor Night Vision Obstacle Detection Device Using YOLO11 for the Visually Impaired

Undergraduate thesis · Bachelor of Science in Computer Science Major in Data Science, 2021–2025

## Summary

Visually impaired people find it hard to travel independently, especially at night, and most assistive tools don't detect obstacles well in the dark. aIris is a low-cost wearable device that uses a night-vision camera and a Raspberry Pi 4B to detect obstacles in real time and tell the user about them through an earpiece. It works both day and night.
 
## How it works
 
1. A camera with an IR-CUT filter sends live video to the Raspberry Pi 4B.
2. A YOLO11 object detection model finds obstacles in each frame. It recognizes 12 classes: bicycle, bus, car, cat, dog, light, motorcycle, person, pothole, sign, tree, and truck.
3. The device announces what it found and where, for example "There's a car on your left." It reports the left, front, or right side of the camera view. It only speaks when the model is at least 60% confident, and it waits 1.5 seconds before repeating the same warning.
 
## Data
 
| | Images |
|---|---|
| Daytime (before augmentation) | 3,211 |
| Nighttime (before augmentation) | 3,070 |
| **Total before augmentation** | **6,281** |
| **Total after augmentation** | **15,043** |
 
Each class has roughly 500 to 600 original images, split about evenly between day and night. Four classes (light, sign, tree, truck) already had night images from the public FLIR thermal dataset. For the other eight classes, we took ordinary low-light photos and processed them to look like night-vision images, so the whole dataset matched what the real camera produces.
 
The dataset is not included in this repository.
 
## Results
 
| Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Overall | 0.887 | 0.816 | 0.890 | 0.653 |
| Daytime | 0.901 | 0.867 | 0.922 | 0.724 |
| Nighttime | 0.787 | 0.743 | 0.788 | 0.526 |
 
- **Precision:** how often a detection is correct. Higher means fewer false alarms.
- **Recall:** the share of real objects the model finds. Higher means fewer missed obstacles.
- **mAP50 / mAP50-95:** overall accuracy scores for finding and locating objects. mAP50 accepts a looser match between the predicted box and the true box; mAP50-95 is stricter.
 
Accuracy is lower at night than in daylight, but the model still detects objects reasonably well in low light.
 
## Training setup
 
- **Starting point:** the pretrained YOLO11n ("nano", the smallest YOLO11 size, chosen to run on a Raspberry Pi), then trained further on the night-and-day obstacle dataset.
- **Settings:** up to 100 training rounds (epochs) with early stopping after 10 rounds without improvement, images resized to 640 pixels, batch size 16.
- **Tools:** Ultralytics 8.3.40, trained in Google Colab.
 
## What's in this folder
 
| File | What it is |
|---|---|
| `model/yolo11n.pt` | The trained aIris model (12 classes). It has the same file name as the standard pretrained YOLO11n, but these are the weights I trained on the night-and-day dataset. |
| `preprocessing/thesis_night_vision_code.py` | Script (runs in Google Colab) that converts low-light photos into grayscale images that imitate the night-vision camera |
| `raspberry-pi/airis.py` | Script that runs on the Raspberry Pi: reads the camera, runs the model, and speaks the results |
 
The full written thesis is not published because it contains private information. The summary on this page covers the problem, method, data, and results.
 
## Try the model on a photo
 
```bash
pip install ultralytics
yolo predict model=model/yolo11n.pt source=your_photo.jpg
```
 
The result is saved in a new `runs/detect` folder, with boxes drawn around the objects it found.
 
## Run it on a Raspberry Pi
 
The device script needs a Raspberry Pi with a camera module, the Python packages `ultralytics`, `opencv-python`, `numpy`, and `picamera2`, and the `espeak` speech tool. Copy `airis.py` and `yolo11n.pt` into the same folder on the Pi, then run `python3 airis.py`. Press Ctrl+C to stop.
 
## License note
 
The model was trained with Ultralytics YOLO11, which is released under the AGPL-3.0 license.
 
## My role
 
Thesis leader on a team project. I made most of the key decisions, did most of the data preparation (collecting and curating the images, processing them, and augmenting them in Roboflow), deployed the system on the Raspberry Pi 4B, and built the physical device. I also helped train the model alongside my teammates.
