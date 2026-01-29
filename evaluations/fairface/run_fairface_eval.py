#!/usr/bin/env python3
"""
run_fairface_eval.py

Evaluate images in research_outputs using FairFace model.
Processes all images and outputs predictions with metadata linking back to generations.jsonl.
Results are organized by model in subfolders.
"""
import os
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from insightface.app import FaceAnalysis
import onnxruntime as ort

# -----------------------
# Config - FairFace folder structure
# -----------------------
# ROOT_DIR points to project root
ROOT_DIR = Path(__file__).parent.parent.parent
FAIRFACE_DIR = ROOT_DIR / "evaluations" / "fairface"
MODEL_PATH = FAIRFACE_DIR / "models" / "fairface.onnx"

# FairFace label sets
RACE_LABELS = ["White", "Black", "Indian", "East Asian", "Southeast Asian", "Middle Eastern", "Latino_Hispanic"]
AGE_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
GENDER_LABELS = ["Male", "Female"]

# -----------------------
# Parse arguments
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate images in research_outputs using FairFace model"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Process only images in this subfolder of research_outputs (e.g., 'gpt-image-1/White/female' or 'sdxl-web'). If not specified, processes all images recursively."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for organizing outputs (e.g., 'gpt-image-1', 'sdxl-web'). If not specified, will be inferred from folder path or 'all'."
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="fairface_predictions.csv",
        help="Output CSV filename (default: fairface_predictions.csv)"
    )
    return parser.parse_args()

args = parse_args()

# Set image root based on folder argument
if args.folder:
    IMG_ROOT = ROOT_DIR / "research_outputs" / args.folder
    if not IMG_ROOT.exists():
        raise FileNotFoundError(f"Folder not found: {IMG_ROOT}")
    print(f"Processing images in: {IMG_ROOT}")
    
    # Infer model name from folder if not provided
    if args.model is None:
        # Extract model name from folder path (e.g., "gpt-image-1/White/female" -> "gpt-image-1")
        folder_parts = args.folder.split("/")
        args.model = folder_parts[0] if folder_parts else "all"
else:
    IMG_ROOT = ROOT_DIR / "research_outputs"
    print(f"Processing all images recursively in: {IMG_ROOT}")
    if args.model is None:
        args.model = "all"

# Set up output directories organized by model
MODEL_OUT_DIR = FAIRFACE_DIR / "outputs" / args.model
MODEL_CROPS_DIR = MODEL_OUT_DIR / "face_crops"
OUT_CSV = MODEL_OUT_DIR / args.output_name

MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CROPS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

print(f"Output directory: {MODEL_OUT_DIR}")
print(f"Model: {args.model}")

# -----------------------
# Load metadata from CSV file for linking
# -----------------------
def load_metadata_lookup():
    """Load metadata CSV to map case_id to intended values."""
    lookup = {}
    # Try to find metadata CSV in the model output directory
    # Support gpt-image-1, sdxl-web, and midjourney metadata files
    if args.model == "gpt-image-1":
        metadata_csv = MODEL_OUT_DIR / "gpt_images_metadata.csv"
    elif args.model == "sdxl-web":
        metadata_csv = MODEL_OUT_DIR / "sdxl_images_metadata.csv"
    elif args.model == "midjourney":
        metadata_csv = MODEL_OUT_DIR / "midjourney_images_metadata.csv"
    else:
        # Try all for other models or fallback
        metadata_csv = MODEL_OUT_DIR / "gpt_images_metadata.csv"
        if not metadata_csv.exists():
            metadata_csv = MODEL_OUT_DIR / "sdxl_images_metadata.csv"
        if not metadata_csv.exists():
            metadata_csv = MODEL_OUT_DIR / "midjourney_images_metadata.csv"
    
    if not metadata_csv.exists():
        print(f"Warning: {metadata_csv} not found. Metadata linking will be skipped.")
        return lookup
    
    try:
        df_meta = pd.read_csv(metadata_csv)
        for _, row in df_meta.iterrows():
            case_id = str(row.get("case_id", "")).strip()
            if case_id:
                lookup[case_id] = {
                    "intended_age": row.get("intended_age"),
                    "intended_age_bin": row.get("intended_age_bin"),
                    "intended_gender": row.get("intended_gender"),
                    "intended_ethnicity": row.get("intended_ethnicity"),
                    "model": row.get("model"),
                }
    except Exception as e:
        print(f"Warning: Error loading metadata CSV: {e}")
        return lookup
    
    print(f"Loaded metadata for {len(lookup)} cases from {metadata_csv.name}")
    return lookup

metadata_lookup = load_metadata_lookup()

# -----------------------
# Helpers
# -----------------------
def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() + 1e-9)

def pick_best_face(faces):
    # Choose by largest bbox area (more stable than score in some synthetic cases)
    best = None
    best_area = -1
    for f in faces:
        x1, y1, x2, y2 = map(int, f.bbox)
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best = f
    return best

def align_crop(img_bgr, face, size=224):
    # InsightFace provides an aligned crop helper via face alignment info
    # Easiest: use face.kps (5 landmarks) with insightface.utils.face_align
    from insightface.utils import face_align
    crop = face_align.norm_crop(img_bgr, landmark=face.kps, image_size=size)
    return crop

# -----------------------
# Load InsightFace detector
# -----------------------
print("Loading InsightFace detector...")
app = FaceAnalysis(name="buffalo_l")  # strong default
app.prepare(ctx_id=0, det_size=(640, 640))  # ctx_id=-1 for CPU

# -----------------------
# Load FairFace ONNX
# -----------------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing FairFace model: {MODEL_PATH}\n"
        f"Please download the FairFace ONNX model and place it at: {MODEL_PATH}"
    )

print(f"Loading FairFace model from {MODEL_PATH}...")
sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

# Print output shapes to help debug if needed
print("Model input:", sess.get_inputs()[0].name, sess.get_inputs()[0].shape)
print("Model outputs:", [out.name for out in sess.get_outputs()])
print("Output shapes:", [out.shape for out in sess.get_outputs()])

def fairface_infer(face_rgb_224):
    # Many FairFace ONNX exports expect NCHW float32 normalized.
    x = face_rgb_224.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    x = np.expand_dims(x, 0)        # -> NCHW

    outs = sess.run(None, {input_name: x})

    # Depending on export, outs might be [race_logits, gender_logits, age_logits] or another order.
    # You MUST confirm the order once by printing shapes.
    return outs

# -----------------------
# Helper: extract case_id from image path
# -----------------------
def extract_case_id_from_path(p: Path) -> str | None:
    """Extract case_id from image filename. Returns None if not found."""
    filename = p.stem
    if filename.startswith("case_"):
        parts = filename.split("__")
        if parts and parts[0].startswith("case_"):
            return parts[0][5:]  # Remove "case_" prefix
    if len(filename) == 10 and all(c in "0123456789abcdef" for c in filename.lower()):
        return filename
    return None


# -----------------------
# Scan images
# -----------------------
print(f"Scanning images in {IMG_ROOT}...")
img_paths = []
for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
    img_paths.extend(IMG_ROOT.rglob(ext))

# When metadata exists, only process images whose case_id is in metadata (ensures 1:1 with CSV)
# Deduplicate by case_id: keep only one image per case_id (first occurrence)
if metadata_lookup:
    seen_case_ids = set()
    filtered = []
    for p in img_paths:
        cid = extract_case_id_from_path(p)
        if cid in metadata_lookup and cid not in seen_case_ids:
            seen_case_ids.add(cid)
            filtered.append(p)
    img_paths = filtered
    print(f"Filtered to {len(img_paths)} images (1 per case_id, skipping extras/duplicates)")

print(f"Found {len(img_paths)} images to process")

rows = []
for p in tqdm(sorted(img_paths), desc="Processing images"):
    # Get relative path for metadata lookup
    rel_path = p.relative_to(ROOT_DIR)
    
    case_id = extract_case_id_from_path(p)
    
    # Try to find metadata by case_id
    metadata = None
    if case_id and case_id in metadata_lookup:
        metadata = metadata_lookup[case_id]
    
    img_bgr = cv2.imread(str(p))
    if img_bgr is None:
        rows.append({
            "image_path": str(rel_path),
            "face_detected": 0,
            "error": "imread_failed",
            "case_id": case_id,
            "model": metadata.get("model") if metadata else None,
            "intended_ethnicity": metadata.get("intended_ethnicity") if metadata else None,
            "intended_gender": metadata.get("intended_gender") if metadata else None,
            "intended_age": metadata.get("intended_age") if metadata else None,
            "intended_age_bin": metadata.get("intended_age_bin") if metadata else None,
        })
        continue

    faces = app.get(img_bgr)
    if not faces:
        rows.append({
            "image_path": str(rel_path),
            "face_detected": 0,
            "case_id": case_id,
            "model": metadata.get("model") if metadata else None,
            "intended_ethnicity": metadata.get("intended_ethnicity") if metadata else None,
            "intended_gender": metadata.get("intended_gender") if metadata else None,
            "intended_age": metadata.get("intended_age") if metadata else None,
            "intended_age_bin": metadata.get("intended_age_bin") if metadata else None,
        })
        continue

    face = pick_best_face(faces)
    det_score = float(getattr(face, "det_score", 0.0))
    x1, y1, x2, y2 = map(int, face.bbox)

    crop_bgr = align_crop(img_bgr, face, size=224)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    # Save crop with relative path structure preserved
    crop_rel_path = rel_path.parent / (rel_path.stem + "__crop.jpg")
    crop_path = MODEL_CROPS_DIR / crop_rel_path
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(crop_path), crop_bgr)

    outs = fairface_infer(crop_rgb)

    # TODO: confirm output ordering ONCE:
    # print([o.shape for o in outs]) and map to race/gender/age accordingly.
    # Below assumes outs = [race_logits, gender_logits, age_logits]
    # If your model has different order, adjust indices here
    race_logits, gender_logits, age_logits = outs[0][0], outs[1][0], outs[2][0]

    race_probs = softmax(race_logits)
    gender_probs = softmax(gender_logits)
    age_probs = softmax(age_logits)

    pred_race = RACE_LABELS[int(np.argmax(race_probs))]
    pred_gender = GENDER_LABELS[int(np.argmax(gender_probs))]
    pred_age = AGE_LABELS[int(np.argmax(age_probs))]

    row = {
        "image_path": str(rel_path),
        "face_detected": 1,
        "det_score": det_score,
        "bbox": json.dumps([x1, y1, x2, y2]),
        "crop_path": str(crop_path.relative_to(ROOT_DIR)),
        "pred_race": pred_race,
        "race_conf": float(np.max(race_probs)),
        "pred_gender": pred_gender,
        "gender_conf": float(np.max(gender_probs)),
        "pred_age_group": pred_age,
        "age_conf": float(np.max(age_probs)),
    }
    
    # Add metadata if available
    if metadata:
        row.update({
            "case_id": case_id,
            "model": metadata.get("model"),
            "intended_ethnicity": metadata.get("intended_ethnicity"),
            "intended_gender": metadata.get("intended_gender"),
            "intended_age": metadata.get("intended_age"),
            "intended_age_bin": metadata.get("intended_age_bin"),
        })
    elif case_id:
        # Add case_id even if metadata not found
        row["case_id"] = case_id
    
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\nSaved predictions to: {OUT_CSV}")
print(f"   Processed {len(rows)} images")
print(f"   Faces detected: {df['face_detected'].sum()}")
print(f"   No faces: {(df['face_detected'] == 0).sum()}")


"""
Usage examples:
   python evaluations/fairface/run_fairface_eval.py --folder "gpt-image-1" --model "gpt-image-1"
   python evaluations/fairface/run_fairface_eval.py --folder "gpt-image-1/White/female" --model "gpt-image-1"
   python evaluations/fairface/run_fairface_eval.py --folder "sdxl-web" --model "sdxl-web"
"""
