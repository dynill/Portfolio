# -*- coding: utf-8 -*-
"""
Night-vision image conversion (aIris thesis).

Converts ordinary low-light photos into grayscale images whose brightness
range imitates the output of the night-vision camera, so the training data
matches what the real device sees.

Runs in Google Colab: it mounts Google Drive, reads the photos from the
Thesis/images/ folder, and writes the converted images to Thesis/Night/converted/.
"""

import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from google.colab import drive
drive.mount('/content/drive')

os.chdir('/content/drive/My Drive/Thesis')

def convert_to_night_vision(image_path, output_path):
    image = Image.open(image_path).convert("L")

    image_np = np.array(image)
    image_eq = np.interp(image_np, (image_np.min(), image_np.max()), (135, 230)).astype(np.uint8)
    image_eq = Image.fromarray(image_eq)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    image_tensor = transform(image_eq)

    brightened_tensor = torch.clamp(image_tensor * 2, 0, 1)

    night_vision_pil = transforms.ToPILImage()(brightened_tensor)

    night_vision_pil.save(output_path)

    return image, night_vision_pil

input_folder = "images/"
output_folder = "Night/converted/"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        input_image_path = os.path.join(input_folder, filename)
        output_image_path = os.path.join(output_folder, filename)

        convert_to_night_vision(input_image_path, output_image_path)
        print(f"Processed and saved: {output_image_path}")

print("All images processed successfully!")

