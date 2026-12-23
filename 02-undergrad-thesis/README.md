# aIris: A Wearable Outdoor Night Vision Obstacle Detection Device Using YOLO11 for the Visually Impaired

Undergraduate thesis · [FILL IN: university, degree, year]

## Summary

Visually impaired people find it hard to travel independently, especially at night, and most assistive tools don't detect obstacles well in the dark. aIris is a low-cost wearable device that uses a night-vision camera and a Raspberry Pi 4B to detect obstacles in real time and tell the user about them through an earpiece. It works both day and night.

## How it works

1. A camera with an IR-CUT filter sends live video to the Raspberry Pi 4B.
2. A YOLO11 object detection model finds obstacles in each frame. It recognizes 12 classes: bicycle, bus, car, cat, dog, light, motorcycle, person, pothole, sign, tree, and truck.
3. The device announces what it found through an earpiece.

## Data

| | Images |
|---|---|
| Daytime (before augmentation) | 3,211 |
| Nighttime (before augmentation) | 3,070 |
| **Total before augmentation** | **6,281** |
| **Total after augmentation** | **15,043** |

Each class has roughly 500 to 600 original images, split about evenly between day and night. Four classes (light, sign, tree, truck) already had night images from the public FLIR thermal dataset. For the other eight classes, we took ordinary low-light photos and processed them to look like night-vision images, so the whole dataset matched what the real camera produces.

The dataset is not included in this repository because [FILL IN: reason].

## Results

| Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Overall | 0.887 | 0.816 | 0.890 | 0.614 |
| Daytime | 0.901 | 0.867 | 0.922 | 0.724 |
| Nighttime | 0.787 | 0.743 | 0.788 | 0.526 |

- **Precision:** how often a detection is correct. Higher means fewer false alarms.
- **Recall:** the share of real objects the model finds. Higher means fewer missed obstacles.
- **mAP50 / mAP50-95:** overall accuracy scores for finding and locating objects. mAP50 accepts a looser match between the predicted box and the true box; mAP50-95 is stricter.

Accuracy is lower at night than in daylight, but the model still detects objects reasonably well in low light.

## What's in this folder

| File | What it is |
|---|---|
| `model/model.pt` | The trained YOLO11 model (PyTorch format) |
| `preprocessing/preprocess_images.py` | Script that processes low-light photos to look like night-vision images |
| `raspberry-pi/run_device.py` | Script that runs on the Raspberry Pi: reads the camera, runs the model, and speaks the results |

The full written thesis is not published because it contains private information. The summary on this page covers the problem, method, data, and results.

## Try the model on a photo

[FILL IN / CHECK: this works if `model.pt` is a standard Ultralytics YOLO11 file. Test it once before publishing.]

```bash
pip install ultralytics
yolo predict model=model/model.pt source=your_photo.jpg
```

The result is saved in a new `runs/detect` folder, with boxes drawn around the objects it found.

## My role

Thesis leader on a team project. I made most of the key decisions, did most of the data preparation (collecting and curating the images, processing them, and augmenting them in Roboflow), deployed the system on the Raspberry Pi 4B, and built the physical device. I also helped train the model alongside my teammates.
