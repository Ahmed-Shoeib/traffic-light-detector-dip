import cv2
import os

def load_images_from_folder(folder, use_subfolders=True):
    images = []
    labels = []

    if use_subfolders:
        for label in os.listdir(folder):
            label_path = os.path.join(folder, label)
            if not os.path.isdir(label_path):
                continue
            for filename in os.listdir(label_path):
                img_path = os.path.join(label_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(label)
    else:
        for filename in os.listdir(folder):
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                labels.append(None)
    return images, labels
