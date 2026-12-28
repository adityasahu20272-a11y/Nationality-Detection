import cv2
import numpy as np
from sklearn.cluster import KMeans


def _hsv_to_color_name(h, s, v):
    if v < 45:
        return "Black"
    if s < 35:
        if v > 200:
            return "White"
        return "Gray"
    if h < 10 or h >= 170:
        return "Red"
    if 10 <= h < 22:
        return "Orange" if v > 130 else "Brown"
    if 22 <= h < 36:
        return "Yellow"
    if 36 <= h < 82:
        return "Green"
    if 82 <= h < 130:
        return "Blue"
    if 130 <= h < 155:
        return "Purple"
    return "Pink"


def detect_dress_color(frame_bgr, face_box):
    """Estimates dominant dress colour from the torso region below the face."""
    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = face_box

    # Estimate torso box below the face
    tx1 = max(0, x - int(w * 0.25))
    tx2 = min(img_w, x + int(w * 1.25))
    ty1 = min(img_h - 1, y + int(h * 1.15))
    ty2 = min(img_h, y + int(h * 2.5))

    if ty2 - ty1 < 15 or tx2 - tx1 < 15:
        return "Not Visible", None

    torso = frame_bgr[ty1:ty2, tx1:tx2]
    resized = cv2.resize(torso, (60, 60))
    pixels = resized.reshape(-1, 3)

    kmeans = KMeans(n_clusters=3, n_init=5, random_state=42)
    labels = kmeans.fit_predict(pixels)
    counts = np.bincount(labels)
    dominant_bgr = kmeans.cluster_centers_[counts.argmax()].astype(np.uint8)

    hsv = cv2.cvtColor(np.uint8([[dominant_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
    color_name = _hsv_to_color_name(int(hsv[0]), int(hsv[1]), int(hsv[2]))
    return color_name, (tx1, ty1, tx2 - tx1, ty2 - ty1)
