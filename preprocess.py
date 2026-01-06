import os
import cv2
import numpy as np

def load_images(data_dir, img_size=64):
    features = []
    labels = []

    for img_name in os.listdir(data_dir):
        img_path = os.path.join(data_dir, img_name)

        if img_name.lower().startswith("cat."):
            label = 0
        elif img_name.lower().startswith("dog."):
            label = 1
        else:
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        features.append(img.flatten())
        labels.append(label)

    return np.array(features), np.array(labels)
