#!/usr/bin/env python3
"""
run_fairface_on_single_image.py

Simple helper script to run the FairFace ONNX model on a single image and
save the predicted age group, gender, and ethnicity (race) to a JSON file.

Default input:
    evaluations/fairface/test/image (2).png

Default output:
    evaluations/fairface/test/image (2)__fairface.json
"""

import json
from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align
import onnxruntime as ort


# ---------------------------------------------------------------------
# Paths and FairFace configuration
# ---------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.parent.parent
FAIRFACE_DIR = ROOT_DIR / "evaluations" / "fairface"
MODEL_PATH = FAIRFACE_DIR / "models" / "fairface.onnx"

# FairFace label sets (must match training config of the ONNX model)
RACE_LABELS = [
    "White",
    "Black",
    "Indian",
    "East Asian",
    "Southeast Asian",
    "Middle Eastern",
    "Latino_Hispanic",
]
AGE_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
GENDER_LABELS = ["Male", "Female"]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() + 1e-9)


def pick_best_face(faces):
    """Choose largest face by bbox area."""
    best = None
    best_area = -1
    for f in faces:
        x1, y1, x2, y2 = map(int, f.bbox)
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best = f
    return best


def align_crop(img_bgr: np.ndarray, face, size: int = 224) -> np.ndarray:
    """Align face using InsightFace landmarks and return a 224x224 BGR crop."""
    crop = face_align.norm_crop(img_bgr, landmark=face.kps, image_size=size)
    return crop


def load_fairface_session() -> Tuple[ort.InferenceSession, str]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing FairFace model: {MODEL_PATH}\n"
            f"Please download the FairFace ONNX model and place it at: {MODEL_PATH}"
        )
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    return sess, input_name


def fairface_infer(
    sess: ort.InferenceSession, input_name: str, face_rgb_224: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run FairFace ONNX on a single 224x224 RGB face crop.

    Returns:
        race_probs, gender_probs, age_probs
    """
    x = face_rgb_224.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    x = np.expand_dims(x, 0)  # -> NCHW

    outs = sess.run(None, {input_name: x})

    # This assumes the ONNX outputs are [race_logits, gender_logits, age_logits]
    # in that order, matching the main run_fairface_eval.py script.
    race_logits, gender_logits, age_logits = outs[0][0], outs[1][0], outs[2][0]

    race_probs = softmax(race_logits)
    gender_probs = softmax(gender_logits)
    age_probs = softmax(age_logits)
    return race_probs, gender_probs, age_probs


def run_on_image(
    image_path: Path,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Run FairFace on a single image.

    Returns:
        (result_dict, error_message)
        - result_dict is None if there was an error.
        - error_message is None on success, or a short string on failure.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return None, "imread_failed"

    # Load InsightFace detector (CPU by default)
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=0, det_size=(640, 640))

    faces = app.get(img_bgr)
    if not faces:
        return None, "no_face_detected"

    face = pick_best_face(faces)
    crop_bgr = align_crop(img_bgr, face, size=224)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    # Load FairFace ONNX once
    sess, input_name = load_fairface_session()
    race_probs, gender_probs, age_probs = fairface_infer(sess, input_name, crop_rgb)

    pred_race_idx = int(np.argmax(race_probs))
    pred_gender_idx = int(np.argmax(gender_probs))
    pred_age_idx = int(np.argmax(age_probs))

    result = {
        "image_path": str(image_path.relative_to(ROOT_DIR)),
        "face_detected": 1,
        "pred_race": RACE_LABELS[pred_race_idx],
        "race_conf": float(race_probs[pred_race_idx]),
        "pred_gender": GENDER_LABELS[pred_gender_idx],
        "gender_conf": float(gender_probs[pred_gender_idx]),
        "pred_age_group": AGE_LABELS[pred_age_idx],
        "age_conf": float(age_probs[pred_age_idx]),
    }
    return result, None


def main():
    # Default image in the test folder
    default_image = FAIRFACE_DIR / "test" / "image (2).png"

    image_path = default_image
    if not image_path.exists():
        raise FileNotFoundError(f"Test image not found: {image_path}")

    print(f"Running FairFace on: {image_path}")
    result, err = run_on_image(image_path)

    out_json_path = FAIRFACE_DIR / "test" / "image (2)__fairface.json"

    if err is not None:
        print(f"Error processing image: {err}")
        out = {
            "image_path": str(image_path.relative_to(ROOT_DIR)),
            "face_detected": 0,
            "error": err,
        }
    else:
        out = result

    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved FairFace prediction JSON to: {out_json_path}")


if __name__ == "__main__":
    main()

