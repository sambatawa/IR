import os
import cv2
import numpy as np


def load_leak_bank(bank_path="patchcore_normal_bank.npz", threshold=0.65):
    state = {
        "ready": False,
        "threshold": threshold,
        "patches": None
    }
    if not os.path.exists(bank_path):
        return state

    data = np.load(bank_path)
    if "patches" in data:
        patches = data["patches"].astype(np.float32)
        if patches.shape[0] > 0:
            state["ready"] = True
            state["patches"] = patches
    return state


def extract_patch_vectors(bgr_image, grid_size=(16, 16)):
    resized = cv2.resize(bgr_image, (640, 640), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0

    rows, cols = grid_size
    cell_h = lab.shape[0] // rows
    cell_w = lab.shape[1] // cols

    vectors = []
    for r in range(rows):
        for c in range(cols):
            y1 = r * cell_h
            y2 = y1 + cell_h
            x1 = c * cell_w
            x2 = x1 + cell_w
            cell = lab[y1:y2, x1:x2]
            vec = np.concatenate([cell.mean(axis=(0, 1)), cell.std(axis=(0, 1))])
            vectors.append(vec)

    return np.array(vectors, dtype=np.float32)


def check_leak_patchcore(bgr_image, state):
    if not state["ready"]:
        return {"is_leak": False, "score": 0.0}

    test_patches = extract_patch_vectors(bgr_image)
    diff = test_patches[:, None, :] - state["patches"][None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    min_dists = np.min(dists, axis=1)
    max_score = float(np.max(min_dists))

    return {
        "is_leak": max_score >= state["threshold"],
        "score": round(max_score, 4)
    }