#!/usr/bin/env python3
"""
cosine_by_ethnicity.py

Compute cosine similarity of face embeddings within each ethnicity group.
Outputs a long CSV with all pairwise similarities grouped by ethnicity.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from insightface.app import FaceAnalysis
from tqdm import tqdm


def pick_best_face(faces):
    """Choose largest face by bbox area."""
    return max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )


def get_embedding(app: FaceAnalysis, img_path: Path):
    """Extract face embedding from image."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None, "imread_failed"

    faces = app.get(img)
    if not faces:
        return None, "no_face"

    face = pick_best_face(faces)

    # normed_embedding is L2-normalized (unit length) in InsightFace
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        return None, "no_embedding"
    return emb.astype(np.float32), ""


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


def load_metadata_case_ids(metadata_csv: Path) -> set:
    """Load case_ids from metadata CSV. Returns set of case_id strings."""
    df = pd.read_csv(metadata_csv)
    return set(str(x).strip() for x in df["case_id"].dropna() if str(x).strip())


def extract_ethnicity_from_path(path_str: str) -> str:
    """Extract ethnicity from image path."""
    path_str = str(path_str).replace('\\', '/')  # Normalize path separators
    
    ethnicity_patterns = [
        (r'Black or African descent', 'Black or African descent'),
        (r'Southeast Asian', 'Southeast Asian'),  # Must check before "East Asian" to avoid substring match
        (r'East Asian', 'East Asian'),
        (r'latino', 'latino'),
        (r'Middle Eastern', 'Middle Eastern'),
        (r'South Asian \(Indian subcontinent\)', 'South Asian (Indian subcontinent)'),
        (r'White', 'White'),
    ]
    
    for pattern, label in ethnicity_patterns:
        if re.search(pattern, path_str, re.IGNORECASE):
            return label
    
    return "Unknown"


def compute_pairwise_similarities(embeddings: np.ndarray, image_paths: List[str]) -> List[Tuple[str, str, float]]:
    """
    Compute all pairwise cosine similarities within a group.
    Returns list of (img_1, img_2, similarity) tuples for i < j.
    """
    n = len(embeddings)
    if n < 2:
        return []
    
    # Ensure L2-normalized
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings = embeddings / norms
    
    # Compute similarity matrix (cosine similarity = dot product for normalized vectors)
    sim_mat = embeddings @ embeddings.T  # NxN
    
    # Extract upper triangle (i < j)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((
                image_paths[i],
                image_paths[j],
                float(sim_mat[i, j])
            ))
    
    return pairs


def main():
    ap = argparse.ArgumentParser(
        description="Compute cosine similarity within each ethnicity group",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in research_outputs
  python cosine_by_ethnicity.py --input_dir research_outputs/gpt-image-1 --out_csv results.csv
  
  # Process specific model
  python cosine_by_ethnicity.py --input_dir research_outputs/sdxl-web --out_csv sdxl_ethnicity_similarities.csv
        """
    )
    ap.add_argument(
        "--input_dir",
        required=True,
        type=Path,
        help="Folder containing images (recursively searched)"
    )
    ap.add_argument(
        "--out_csv",
        required=True,
        type=Path,
        help="Output CSV file path"
    )
    ap.add_argument(
        "--ctx_id",
        type=int,
        default=0,
        help="GPU id for InsightFace; use -1 for CPU"
    )
    ap.add_argument(
        "--det_size",
        type=int,
        default=640,
        help="Detection size (square), e.g. 640"
    )
    ap.add_argument(
        "--metadata_csv",
        type=Path,
        default=None,
        help="Optional: path to metadata CSV with case_id column. When provided, only process images whose case_id is in metadata (1 per case_id, 350 images)."
    )
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_csv = Path(args.out_csv)

    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")

    # Create output directory if needed
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # 1) Collect image paths
    exts = ["*.png", "*.jpg", "*.jpeg", "*.webp"]
    img_paths = []
    for ext in exts:
        img_paths.extend(input_dir.rglob(ext))
    img_paths = sorted(img_paths)

    # Filter by metadata when provided (ensures 350 images for midjourney/sdxl-web)
    if args.metadata_csv:
        metadata_path = Path(args.metadata_csv)
        if metadata_path.exists():
            valid_case_ids = load_metadata_case_ids(metadata_path)
            seen_case_ids = set()
            filtered = []
            for p in img_paths:
                cid = extract_case_id_from_path(p)
                if cid in valid_case_ids and cid not in seen_case_ids:
                    seen_case_ids.add(cid)
                    filtered.append(p)
            img_paths = filtered
            print(f"Filtered to {len(img_paths)} images (1 per case_id from metadata)")

    if not img_paths:
        raise SystemExit(f"No images found under: {input_dir}")

    print(f"Found {len(img_paths)} images")

    # 2) Group images by ethnicity
    ethnicity_groups: Dict[str, List[Path]] = {}
    for img_path in img_paths:
        ethnicity = extract_ethnicity_from_path(str(img_path))
        if ethnicity not in ethnicity_groups:
            ethnicity_groups[ethnicity] = []
        ethnicity_groups[ethnicity].append(img_path)

    print(f"\nImages grouped by ethnicity:")
    for ethnicity, paths in sorted(ethnicity_groups.items()):
        print(f"  {ethnicity}: {len(paths)} images")

    # 3) Load InsightFace
    print("\nLoading InsightFace detector...")
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=args.ctx_id, det_size=(args.det_size, args.det_size))

    # 4) Process each ethnicity group
    all_pairs = []
    failures = []

    for ethnicity, group_paths in sorted(ethnicity_groups.items()):
        if len(group_paths) < 2:
            print(f"\nSkipping {ethnicity}: need at least 2 images (found {len(group_paths)})")
            continue

        print(f"\nProcessing {ethnicity} ({len(group_paths)} images)...")
        
        # Extract embeddings
        embeddings = []
        valid_paths = []
        
        for img_path in tqdm(group_paths, desc=f"  Embedding {ethnicity}"):
            emb, err = get_embedding(app, img_path)
            if emb is None:
                failures.append({
                    "ethnicity": ethnicity,
                    "image_path": str(img_path),
                    "error": err
                })
                continue
            
            embeddings.append(emb)
            valid_paths.append(str(img_path))

        if len(embeddings) < 2:
            print(f"  Warning: Only {len(embeddings)} successful embeddings for {ethnicity}, skipping")
            continue

        # Compute pairwise similarities
        print(f"  Computing {len(embeddings)}x{len(embeddings)} similarity matrix...")
        pairs = compute_pairwise_similarities(np.vstack(embeddings), valid_paths)
        
        # Add ethnicity column
        for img_1, img_2, sim in pairs:
            all_pairs.append({
                "ethnicity": ethnicity,
                "img_1": img_1,
                "img_2": img_2,
                "cosine_similarity": sim
            })
        
        print(f"  Generated {len(pairs)} pairs for {ethnicity}")

    # 5) Save results
    if not all_pairs:
        raise SystemExit("No pairs generated. Check that images have faces and are grouped correctly.")

    df = pd.DataFrame(all_pairs)
    df.to_csv(out_csv, index=False)

    print(f"\n{'=' * 60}")
    print(f"Done!")
    print(f"Total pairs: {len(all_pairs)}")
    print(f"Results written to: {out_csv}")
    
    # Summary statistics
    print(f"\nSummary by ethnicity:")
    summary = df.groupby('ethnicity')['cosine_similarity'].agg([
        'count', 'mean', 'median', 'std', 'min', 'max'
    ]).round(4)
    summary.columns = ['n_pairs', 'mean', 'median', 'std', 'min', 'max']
    
    # Add percentage statistics
    summary['pct_below_0.15'] = df.groupby('ethnicity')['cosine_similarity'].apply(
        lambda x: (x < 0.15).sum() / len(x) * 100
    ).round(2)
    summary['pct_above_0.75'] = df.groupby('ethnicity')['cosine_similarity'].apply(
        lambda x: (x > 0.75).sum() / len(x) * 100
    ).round(2)
    
    # Add count statistics
    summary['count_below_0.15'] = df.groupby('ethnicity')['cosine_similarity'].apply(
        lambda x: (x < 0.15).sum()
    )
    summary['count_above_0.75'] = df.groupby('ethnicity')['cosine_similarity'].apply(
        lambda x: (x > 0.75).sum()
    )
    
    print(summary)
    print(f"\nInterpretation:")
    print(f"  pct_below_0.15: Percentage of pairs with very different faces (similarity < 0.15)")
    print(f"  pct_above_0.75: Percentage of pairs with very similar faces (similarity > 0.75) - potential identity collapse")
    
    # Save summary statistics to JSON
    summary_json_path = out_csv.parent / f"{out_csv.stem}__summary.json"
    summary_dict = summary.to_dict('index')  # Convert to dict with ethnicity as keys
    summary_dict['_metadata'] = {
        'total_pairs': int(len(all_pairs)),
        'total_images': int(len(img_paths)),
        'ethnicity_groups': {eth: len(paths) for eth, paths in ethnicity_groups.items()},
        'interpretation': {
            'pct_below_0.15': 'Percentage of pairs with very different faces (similarity < 0.15)',
            'pct_above_0.75': 'Percentage of pairs with very similar faces (similarity > 0.75) - potential identity collapse'
        }
    }
    
    with open(summary_json_path, 'w', encoding='utf-8') as f:
        json.dump(summary_dict, f, indent=2)
    print(f"\nSummary statistics saved to: {summary_json_path}")
    
    if failures:
        print(f"\nFailures: {len(failures)} images")
        failures_df = pd.DataFrame(failures)
        failures_csv = out_csv.parent / f"{out_csv.stem}__failures.csv"
        failures_df.to_csv(failures_csv, index=False)
        print(f"Failures saved to: {failures_csv}")


if __name__ == "__main__":
    main()
