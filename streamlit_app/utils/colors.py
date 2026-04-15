import cv2
import numpy as np


def mask_hsv(frame_bgr, lo, hi):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lo = np.array(lo, dtype=np.uint8)
    hi = np.array(hi, dtype=np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.medianBlur(mask, 5)
    return mask


def centroid_of_mask(mask):
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)
