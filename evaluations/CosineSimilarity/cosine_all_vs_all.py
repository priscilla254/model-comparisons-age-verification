#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from insightface.app import FaceAnalysis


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
    import pandas as pd
    df = pd.read_csv(metadata_csv)
    return set(str(x).strip() for x in df["case_id"].dropna() if str(x).strip())


def pick_best_face(faces):
    # choose largest face by bbox area
    return max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )


def get_embedding(app: FaceAnalysis, img_path: Path):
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


def upper_triangle_pairs(sim_mat: np.ndarray, ids: list[str]):
    """
    Yield (id_i, id_j, sim) for i < j.
    """
    n = sim_mat.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            yield ids[i], ids[j], float(sim_mat[i, j])


def compute_summary_from_matrix(sim_mat: np.ndarray):
    """
    sim_mat is NxN cosine similarity with diag=1.
    Compute summary stats on off-diagonal entries only.
    """
    n = sim_mat.shape[0]
    assert sim_mat.shape == (n, n)

    # Off-diagonal mask
    mask = ~np.eye(n, dtype=bool)
    sims = sim_mat[mask]

    summary = {
        "n_images_with_embeddings": int(n),
        "n_pairs": int(n * (n - 1) / 2),
        "pairwise_mean": float(np.mean(sims)),
        "pairwise_median": float(np.median(sims)),
        "pairwise_std": float(np.std(sims)),
        "pairwise_p95": float(np.quantile(sims, 0.95)),
        "pairwise_p99": float(np.quantile(sims, 0.99)),
        "pct_pairs_gt_0p75": float(np.mean(sims > 0.75)),
        "pct_pairs_gt_0p80": float(np.mean(sims > 0.80)),
        "pct_pairs_gt_0p85": float(np.mean(sims > 0.85)),
    }
    return summary


def nearest_neighbors(sim_mat: np.ndarray, ids: list[str]):
    """
    For each image, find its nearest neighbor (max similarity excluding self).
    Returns a DataFrame with per-image NN info.
    """
    n = sim_mat.shape[0]
    # set diagonal to -inf so argmax never picks itself
    mat = sim_mat.copy()
    np.fill_diagonal(mat, -np.inf)

    nn_idx = np.argmax(mat, axis=1)
    nn_sim = mat[np.arange(n), nn_idx]

    df = pd.DataFrame({
        "image_id": ids,
        "nn_image_id": [ids[j] for j in nn_idx],
        "nn_similarity": nn_sim.astype(float),
    })
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True, help="e.g., gpt-image, dalle, midjourney, sdxl-web")
    ap.add_argument("--input_dir", required=True, help="Folder containing images (recursively searched)")
    ap.add_argument("--out_dir", required=True, help="Output folder for CSV/JSON results")
    ap.add_argument("--ctx_id", type=int, default=0, help="GPU id for InsightFace; use -1 for CPU")
    ap.add_argument("--det_size", type=int, default=640, help="Detection size (square), e.g. 640")
    ap.add_argument("--save_all_pairs", action="store_true",
                    help="If set, saves all_pairs.csv with ~N*(N-1)/2 rows (61k for N=350)")
    ap.add_argument("--top_k_pairs", type=int, default=200,
                    help="Also saves top_k most similar pairs for quick inspection")
    ap.add_argument("--metadata_csv", type=str, default=None,
                    help="Optional: path to metadata CSV with case_id column. When provided, only process images whose case_id is in metadata (1 per case_id, 350 images).")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Collect image paths (only these extensions; non-image files e.g. .tem are skipped)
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

    # 2) Load InsightFace (embedding + detection)
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=args.ctx_id, det_size=(args.det_size, args.det_size))

    # 3) Extract embeddings
    ids = []
    embs = []
    failures = []

    for p in tqdm(img_paths, desc=f"Embedding: {args.model_name}"):
        emb, err = get_embedding(app, p)
        if emb is None:
            failures.append({"image_path": str(p), "error": err})
            continue
        ids.append(str(p))  # use full path as ID (safe + unique)
        embs.append(emb)

    n_ok = len(ids)
    n_total = len(img_paths)

    # Save failures log
    pd.DataFrame(failures).to_csv(out_dir / f"{args.model_name}__embedding_failures.csv", index=False)

    if n_ok < 2:
        raise SystemExit(f"Not enough embeddings extracted ({n_ok}/{n_total}). Check failures CSV.")

    E = np.vstack(embs)  # shape (N, 512)
    # Ensure L2-normalized (defensive)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    E = E / norms

    # 4) All-vs-all cosine similarity matrix (dot product)
    # sim_mat[i,j] = cos(E[i], E[j])
    sim_mat = E @ E.T  # NxN float32

    # 5) Summary stats
    summary = compute_summary_from_matrix(sim_mat)
    summary.update({
        "model": args.model_name,
        "n_images_total": int(n_total),
        "n_embeddings_success": int(n_ok),
        "embedding_success_rate": float(n_ok / n_total),
        "ctx_id": args.ctx_id,
        "det_size": args.det_size,
    })

    with (out_dir / f"{args.model_name}__summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 6) Nearest-neighbour table (best for identity-collapse narrative)
    nn_df = nearest_neighbors(sim_mat, ids)
    nn_df.to_csv(out_dir / f"{args.model_name}__nearest_neighbors.csv", index=False)

    # Extra NN summary (very interpretable)
    nn_sims = nn_df["nn_similarity"].to_numpy()
    nn_summary = {
        "nn_mean": float(np.mean(nn_sims)),
        "nn_median": float(np.median(nn_sims)),
        "nn_p95": float(np.quantile(nn_sims, 0.95)),
        "pct_images_nn_gt_0p75": float(np.mean(nn_sims > 0.75)),
        "pct_images_nn_gt_0p80": float(np.mean(nn_sims > 0.80)),
        "pct_images_nn_gt_0p85": float(np.mean(nn_sims > 0.85)),
    }
    with (out_dir / f"{args.model_name}__nn_summary.json").open("w", encoding="utf-8") as f:
        json.dump(nn_summary, f, indent=2)

    # 7) Optional: save all pairs (i<j) as a CSV
    if args.save_all_pairs:
        rows = list(upper_triangle_pairs(sim_mat, ids))
        pairs_df = pd.DataFrame(rows, columns=["img_1", "img_2", "cosine_similarity"])
        pairs_df.insert(0, "model", args.model_name)
        pairs_df.to_csv(out_dir / f"{args.model_name}__all_pairs.csv", index=False)

    # 8) Save top-K most similar pairs for inspection
    # Build upper triangle indices efficiently
    n = sim_mat.shape[0]
    tri_i, tri_j = np.triu_indices(n, k=1)
    tri_s = sim_mat[tri_i, tri_j]
    k = min(args.top_k_pairs, tri_s.shape[0])
    top_idx = np.argpartition(tri_s, -k)[-k:]
    # sort descending
    top_idx = top_idx[np.argsort(tri_s[top_idx])[::-1]]

    top_pairs = pd.DataFrame({
        "model": args.model_name,
        "img_1": [ids[i] for i in tri_i[top_idx]],
        "img_2": [ids[j] for j in tri_j[top_idx]],
        "cosine_similarity": tri_s[top_idx].astype(float),
    })
    top_pairs.to_csv(out_dir / f"{args.model_name}__top_{k}_pairs.csv", index=False)

    print("\nDone.")
    print(f"Total images: {n_total}")
    print(f"Embeddings: {n_ok} (success rate {n_ok/n_total:.2%})")
    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
