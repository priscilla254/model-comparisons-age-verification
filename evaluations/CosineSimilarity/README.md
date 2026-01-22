# Cosine Similarity Evaluation

This folder contains scripts for evaluating face diversity and detecting identity collapse in generated images using cosine similarity of face embeddings.

## What is This?

This evaluation measures how similar faces are across all images in a dataset. It uses InsightFace to extract 512-dimensional face embeddings, then computes pairwise cosine similarity between all images. This helps identify:

- **Identity collapse**: When a model generates very similar faces (high similarity scores)
- **Diversity**: How diverse the generated faces are (low average similarity = more diverse)
- **Near-duplicates**: Images that are almost identical to each other
- **Model comparison**: Compare similarity distributions across different models

## Structure

```
evaluations/
└── CosineSimilarity/
    ├── cosine_all_vs_all.py    # Main evaluation script
    ├── README.md                # This file
    └── outputs/                 # Output directory (created when running)
        ├── gpt-image-1/         # Results for GPT images
        │   ├── gpt-image-1__summary.json
        │   ├── gpt-image-1__nearest_neighbors.csv
        │   ├── gpt-image-1__nn_summary.json
        │   ├── gpt-image-1__top_200_pairs.csv
        │   └── gpt-image-1__embedding_failures.csv
        ├── sdxl-web/            # Results for SDXL images
        └── ...                  # Other models
```

## Usage

### Evaluate GPT images

**Bash/Linux/Mac:**
```bash
python evaluations/CosineSimilarity/cosine_all_vs_all.py \
    --model_name "gpt-image-1" \
    --input_dir "research_outputs/gpt-image-1" \
    --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1"
```

**PowerShell (Windows):**
```powershell
python evaluations/CosineSimilarity/cosine_all_vs_all.py `
    --model_name "gpt-image-1" `
    --input_dir "research_outputs/gpt-image-1" `
    --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1"
```

**Or on a single line:**
```powershell
python evaluations/CosineSimilarity/cosine_all_vs_all.py --model_name "gpt-image-1" --input_dir "research_outputs/gpt-image-1" --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1"
```

### Evaluate SDXL images

**Bash:**
```bash
python evaluations/CosineSimilarity/cosine_all_vs_all.py \
    --model_name "sdxl-web" \
    --input_dir "research_outputs/sdxl-web" \
    --out_dir "evaluations/CosineSimilarity/outputs/sdxl-web"
```

**PowerShell:**
```powershell
python evaluations/CosineSimilarity/cosine_all_vs_all.py --model_name "sdxl-web" --input_dir "research_outputs/sdxl-web" --out_dir "evaluations/CosineSimilarity/outputs/sdxl-web"
```

### Evaluate specific subfolder

**Bash:**
```bash
python evaluations/CosineSimilarity/cosine_all_vs_all.py \
    --model_name "gpt-image-1" \
    --input_dir "research_outputs/gpt-image-1/White/female" \
    --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1-white-female"
```

**PowerShell:**
```powershell
python evaluations/CosineSimilarity/cosine_all_vs_all.py --model_name "gpt-image-1" --input_dir "research_outputs/gpt-image-1/White/female" --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1-white-female"
```

### Save all pairwise similarities (optional, large file)

**Bash:**
```bash
python evaluations/CosineSimilarity/cosine_all_vs_all.py \
    --model_name "gpt-image-1" \
    --input_dir "research_outputs/gpt-image-1" \
    --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1" \
    --save_all_pairs
```

**PowerShell:**
```powershell
python evaluations/CosineSimilarity/cosine_all_vs_all.py --model_name "gpt-image-1" --input_dir "research_outputs/gpt-image-1" --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1" --save_all_pairs
```

**Note**: For 350 images, `--save_all_pairs` creates a CSV with ~61,000 rows (all N×(N-1)/2 pairs).

## Arguments

- `--model_name` (required): Model identifier (e.g., `"gpt-image-1"`, `"sdxl-web"`, `"midjourney"`)
- `--input_dir` (required): Folder containing images (recursively searched for `.png`, `.jpg`, `.jpeg`, `.webp`)
- `--out_dir` (required): Output folder for CSV/JSON results
- `--ctx_id` (optional): GPU ID for InsightFace (default: `0`, use `-1` for CPU)
- `--det_size` (optional): Detection size in pixels (default: `640`)
- `--save_all_pairs` (optional): If set, saves all pairwise similarities (large file)
- `--top_k_pairs` (optional): Number of top similar pairs to save (default: `200`)

## Output Files

For a model named `gpt-image-1`, the script generates:

### 1. `gpt-image-1__summary.json`
Overall statistics on all pairwise similarities:
- `n_images_with_embeddings`: Number of images successfully processed
- `n_pairs`: Total number of unique pairs (N×(N-1)/2)
- `pairwise_mean`: Mean cosine similarity across all pairs
- `pairwise_median`: Median cosine similarity
- `pairwise_std`: Standard deviation of similarities
- `pairwise_p95`: 95th percentile similarity
- `pairwise_p99`: 99th percentile similarity
- `pct_pairs_gt_0p75`: Percentage of pairs with similarity > 0.75
- `pct_pairs_gt_0p80`: Percentage of pairs with similarity > 0.80
- `pct_pairs_gt_0p85`: Percentage of pairs with similarity > 0.85
- `model`: Model name
- `n_images_total`: Total images found
- `n_embeddings_success`: Number of successful embeddings
- `embedding_success_rate`: Success rate (0.0 to 1.0)

### 2. `gpt-image-1__nearest_neighbors.csv`
For each image, its most similar other image:
- `image_id`: Full path to the image
- `nn_image_id`: Full path to the nearest neighbor (most similar image)
- `nn_similarity`: Cosine similarity score (0.0 to 1.0, higher = more similar)

**Use case**: Identify potential duplicates or near-duplicates. High `nn_similarity` values indicate identity collapse.

### 3. `gpt-image-1__nn_summary.json`
Statistics on nearest-neighbor similarities:
- `nn_mean`: Mean nearest-neighbor similarity
- `nn_median`: Median nearest-neighbor similarity
- `nn_p95`: 95th percentile of nearest-neighbor similarities
- `pct_images_nn_gt_0p75`: Percentage of images with NN similarity > 0.75
- `pct_images_nn_gt_0p80`: Percentage of images with NN similarity > 0.80
- `pct_images_nn_gt_0p85`: Percentage of images with NN similarity > 0.85

### 4. `gpt-image-1__top_200_pairs.csv`
Top 200 most similar image pairs (default, configurable with `--top_k_pairs`):
- `model`: Model name
- `img_1`: Full path to first image
- `img_2`: Full path to second image
- `cosine_similarity`: Cosine similarity score (0.0 to 1.0)

**Use case**: Manual inspection of the most similar faces to identify patterns or issues.

### 5. `gpt-image-1__embedding_failures.csv`
Images that failed during embedding extraction:
- `image_path`: Full path to the failed image
- `error`: Error type (`"imread_failed"`, `"no_face"`, or `"no_embedding"`)

### 6. `gpt-image-1__all_pairs.csv` (optional, only if `--save_all_pairs` is set)
All pairwise similarities (N×(N-1)/2 rows):
- `model`: Model name
- `img_1`: Full path to first image
- `img_2`: Full path to second image
- `cosine_similarity`: Cosine similarity score

**Warning**: Large file size. For 350 images, this creates ~61,000 rows.

## How It Works

### 1. Face Embedding Extraction
- Uses InsightFace (`buffalo_l` model) to detect and extract face embeddings
- For each image:
  - Detects all faces
  - Selects the largest face (by bounding box area)
  - Extracts a 512-dimensional face embedding (L2-normalized)
- Embeddings are unit vectors, making cosine similarity = dot product

### 2. Similarity Matrix Computation
- Computes an N×N cosine similarity matrix where `sim_mat[i,j]` = similarity between image i and image j
- Since embeddings are normalized, cosine similarity = `E @ E.T` (matrix multiplication)
- Diagonal values are 1.0 (each image is identical to itself)

### 3. Analysis
- **Pairwise statistics**: Computes mean, median, percentiles on all off-diagonal similarities
- **Nearest neighbors**: For each image, finds the most similar other image
- **Top-K pairs**: Identifies the K most similar pairs for inspection

## Interpreting Results

### Cosine Similarity Scores
- **0.0 - 0.5**: Very different faces (good diversity)
- **0.5 - 0.7**: Somewhat similar faces (moderate diversity)
- **0.7 - 0.85**: Very similar faces (potential identity collapse)
- **0.85 - 1.0**: Nearly identical faces (severe identity collapse or duplicates)

### Red Flags
- **High `pairwise_mean`** (> 0.7): Model generates very similar faces across the board
- **High `pct_pairs_gt_0p85`** (> 10%): Many pairs are nearly identical
- **High `nn_mean`** (> 0.8): Most images have a very similar match
- **High `pct_images_nn_gt_0p85`** (> 20%): Many images are near-duplicates

### Good Signs
- **Low `pairwise_mean`** (< 0.5): Diverse faces across the dataset
- **Low `nn_mean`** (< 0.6): Most images are reasonably unique
- **Low `pct_pairs_gt_0p85`** (< 1%): Very few near-duplicates

## Requirements

- `insightface` (for face detection and embedding extraction)
- `opencv-python-headless` (for image loading)
- `pandas` (for data manipulation and CSV output)
- `numpy` (for matrix operations)
- `tqdm` (for progress bars)

## Performance

- **Processing time**: Approximately 0.5-2 seconds per image (depends on GPU/CPU and image size)
- **Memory**: Moderate (stores N×N similarity matrix in memory)
- **GPU recommended**: InsightFace runs much faster on GPU (`--ctx_id 0`) than CPU (`--ctx_id -1`)

## Example Analysis Workflow

1. **Run evaluation** on each model:
   
   **Bash:**
   ```bash
   python evaluations/CosineSimilarity/cosine_all_vs_all.py \
       --model_name "gpt-image-1" \
       --input_dir "research_outputs/gpt-image-1" \
       --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1"
   ```
   
   **PowerShell:**
   ```powershell
   python evaluations/CosineSimilarity/cosine_all_vs_all.py --model_name "gpt-image-1" --input_dir "research_outputs/gpt-image-1" --out_dir "evaluations/CosineSimilarity/outputs/gpt-image-1"
   ```

2. **Compare summary statistics** across models:
   - Load `*__summary.json` files
   - Compare `pairwise_mean` and `pairwise_median`
   - Lower values = more diverse faces

3. **Inspect nearest neighbors**:
   - Load `*__nearest_neighbors.csv`
   - Filter for high similarity scores (> 0.85)
   - Visually inspect these pairs to confirm identity collapse

4. **Review top similar pairs**:
   - Open `*__top_200_pairs.csv`
   - Sort by `cosine_similarity` descending
   - Manually check if high-similarity pairs are problematic

## Integration with Other Evaluations

The cosine similarity results can be combined with other evaluations:

- **FairFace**: Compare similarity scores with prediction accuracy
- **OFIQ**: Check if low-quality images have different similarity patterns
- **Metadata**: Correlate similarity with intended ethnicity/gender/age

Example:
```python
import pandas as pd
import json

# Load cosine similarity results
nn_df = pd.read_csv("evaluations/CosineSimilarity/outputs/gpt-image-1/gpt-image-1__nearest_neighbors.csv")
summary = json.load(open("evaluations/CosineSimilarity/outputs/gpt-image-1/gpt-image-1__summary.json"))

# Load FairFace predictions
fairface_df = pd.read_csv("evaluations/fairface/outputs/gpt-image-1/fairface_predictions.csv")

# Analyze: Do high-similarity pairs have similar FairFace predictions?
# (Merge on image paths and compare pred_race, pred_gender, etc.)
```
