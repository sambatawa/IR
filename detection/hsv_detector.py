import cv2
import numpy as np

def create_hsv_config(min_area=350):
    config = {
        "lower_blue": np.array([109, 255, 217], dtype=np.uint8),
        "upper_blue": np.array([111, 255, 217], dtype=np.uint8),
        "min_area": min_area,
        "kernel": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    }
    return config


def detect_blue_hsv(bgr_image, config):
    resized = cv2.resize(bgr_image, (640, 640), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, config["lower_blue"], config["upper_blue"])

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, config["kernel"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, config["kernel"])

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    findings = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= config["min_area"]:
            x, y, w, h = cv2.boundingRect(contour)
            findings.append({
                "label": "anomali_biru_hsv",
                "area": float(area),
                "bbox": [int(x), int(y), int(w), int(h)]
            })

    return findings, mask