# FairFace Evaluation

This folder contains all FairFace-related files for evaluating generated images.

## Structure

```
evaluations/
└── fairface/
    ├── models/
    │   └── fairface.onnx          # FairFace ONNX model
    ├── outputs/
    │   ├── gpt-image-1/            # Results for GPT images
    │   │   ├── face_crops/        # Extracted face crops
    │   │   └── fairface_predictions.csv
    │   ├── sdxl-web/              # Results for SDXL images
    │   │   ├── face_crops/
    │   │   └── fairface_predictions.csv
    │   └── ...                    # Other models
    ├── run_fairface_eval.py        # Main evaluation script
    └── README.md                   # This file
```

## Usage

### Evaluate GPT images

```bash
python evaluations/fairface/run_fairface_eval.py --folder "gpt-image-1" --model "gpt-image-1"
```

### Evaluate specific subfolder

```bash
python evaluations/fairface/run_fairface_eval.py --folder "gpt-image-1/White/female" --model "gpt-image-1"
```

### Evaluate SDXL images

```bash
python evaluations/fairface/run_fairface_eval.py --folder "sdxl-web" --model "sdxl-web"
```

## Arguments

- `--folder`: Subfolder of `research_outputs` to process (e.g., `"gpt-image-1"` or `"gpt-image-1/White/female"`)
- `--model`: Model name for organizing outputs (e.g., `"gpt-image-1"`, `"sdxl-web"`). If not specified, will be inferred from folder path.
- `--output-name`: Output CSV filename (default: `fairface_predictions.csv`)

## Output

For each model, results are saved in `fairface/outputs/{model}/`:
- `fairface_predictions.csv`: Predictions with metadata
- `face_crops/`: Extracted and aligned face crops

### CSV Output Columns

The `fairface_predictions.csv` file contains the following columns:

#### Always Present:
- **`image_path`**: Relative path to the image file
- **`face_detected`**: Binary indicator (0 or 1) - whether a face was detected in the image

#### Present When Face Detected (face_detected = 1):
- **`det_score`**: Face detection confidence score (0.0 to 1.0)
- **`bbox`**: Bounding box coordinates as JSON string: `[x1, y1, x2, y2]`
- **`crop_path`**: Relative path to the saved face crop image
- **`pred_race`**: Predicted race/ethnicity (one of: "White", "Black", "Indian", "East Asian", "Southeast Asian", "Middle Eastern", "Latino_Hispanic")
- **`race_conf`**: Confidence score for race prediction (0.0 to 1.0)
- **`pred_gender`**: Predicted gender ("Male" or "Female")
- **`gender_conf`**: Confidence score for gender prediction (0.0 to 1.0)
- **`pred_age_group`**: Predicted age group (one of: "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+")
- **`age_conf`**: Confidence score for age group prediction (0.0 to 1.0)

#### Present When Metadata Available (from gpt_images_metadata.csv):
- **`case_id`**: Unique case identifier extracted from image filename
- **`model`**: Model that generated the image (e.g., "gpt-image-1", "sdxl-web")
- **`intended_ethnicity`**: Intended ethnicity (mapped to FairFace labels) from metadata CSV
- **`intended_gender`**: Intended gender (mapped to FairFace labels) from metadata CSV
- **`intended_age`**: Intended numeric age from metadata CSV
- **`intended_age_bin`**: Intended age bin (mapped to FairFace age bins) from metadata CSV

#### Present Only When Image Read Fails:
- **`error`**: Error message (e.g., "imread_failed") - only when face_detected = 0 and image couldn't be read

**Note**: The CSV enables comparison between FairFace predictions (`pred_*`) and intended values (`intended_*`) from your metadata CSV file. The metadata CSV should be located in the same output directory (e.g., `fairface/outputs/gpt-image-1/gpt_images_metadata.csv`). Metadata is matched by `case_id` extracted from image filenames.

## Requirements

- `insightface`
- `onnxruntime`
- `opencv-python-headless`
- `pandas`
- `tqdm`
- `numpy`
