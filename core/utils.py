import os
import shutil
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_correspondences(file_path: str):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    correspondences = []
    for line in lines:
        values = list(map(float, line.split()))
        coords = np.array(values).reshape(2, 2)
        correspondences.append(coords)
    return np.array(correspondences)


def create_image_dictionary(image_directory, correspondences_directory):
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    sorted_images = sorted(
        f for f in os.listdir(image_directory)
        if os.path.splitext(f)[1].lower() in img_exts
    )
    no_of_images = len(sorted_images)

    raw_to_idx = {}
    for idx, fname in enumerate(sorted_images):
        stem = os.path.splitext(fname)[0]
        try:
            raw_to_idx[int(stem)] = idx
        except ValueError:
            pass

    needs_remap = ('box' in correspondences_directory or 'boot' in correspondences_directory)

    image_dictionary = defaultdict(list)
    new_directory = correspondences_directory

    for file_name in os.listdir(correspondences_directory):
        if not file_name.lower().endswith('.txt'):
            continue
        parts = file_name.split('_')
        if len(parts) != 2:
            continue
        try:
            raw_a = int(parts[0])
            raw_b = int(parts[1].split('.')[0])
        except ValueError:
            continue

        if needs_remap:
            if raw_a not in raw_to_idx or raw_b not in raw_to_idx:
                continue
            idx_a = raw_to_idx[raw_a]
            idx_b = raw_to_idx[raw_b]
            new_filename = f"{min(idx_a, idx_b)}_{max(idx_a, idx_b)}.txt"
            new_directory = correspondences_directory + '_renamed'
            os.makedirs(new_directory, exist_ok=True)
            shutil.copyfile(
                os.path.join(correspondences_directory, file_name),
                os.path.join(new_directory, new_filename)
            )
            image_idx2 = max(idx_a, idx_b)
        else:
            image_idx2 = max(raw_a, raw_b)
            new_filename = file_name

        image_dictionary[image_idx2].append(new_filename)

    no_of_images = max(no_of_images, (max(image_dictionary.keys()) + 1) if image_dictionary else 0)
    return no_of_images, image_dictionary, new_directory


def visualize_correspondences(img1_path: str, img2_path: str, correspondences):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    for correspondence in correspondences:
        (x1, y1), (x2, y2) = correspondence
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        cv2.circle(img1, pt1, 5, (0, 0, 255), -1)
        cv2.circle(img2, pt2, 5, (0, 0, 255), -1)
        cv2.arrowedLine(img1, pt1, pt2, (255, 0, 0), 2)
        cv2.arrowedLine(img2, pt2, pt1, (255, 0, 0), 2)

    vis = np.concatenate((img1, img2), axis=1)
    plt.figure(figsize=(10, 5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()


def get_projection_matrix(K, R, C):
    return np.dot(K, np.dot(R, np.hstack((np.eye(3), -C.reshape(3, 1)))))


def extract_rows_from_projection_matrix(P):
    return P[0, :].reshape(1, 4), P[1, :].reshape(1, 4), P[2, :].reshape(1, 4)


def pi_inv(x):
    return np.append(x, 1)
