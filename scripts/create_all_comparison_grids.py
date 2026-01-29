#!/usr/bin/env python3
"""
create_all_comparison_grids.py

Creates comparison grids for all ethnicity/gender combinations.
Excludes DALL-E column if the folder for that ethnicity doesn't exist.
Stores grids in features_analysis folder.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
import argparse

# Model order for consistent display
MODEL_ORDER = ["gpt-image-1", "midjourney", "dall-e-3", "sdxl-web"]
MODEL_DISPLAY_NAMES = {
    "gpt-image-1": "GPT-Image",
    "midjourney": "Midjourney",
    "dall-e-3": "DALL-E",
    "sdxl-web": "SDXL-Web"
}

DEFAULT_JSONL = Path("research_outputs") / "generations.jsonl"
OUTPUT_DIR = Path("research_outputs")
# Grids written to features_analysis/comparison_grids (project root)
FEATURES_ANALYSIS_DIR = Path("features_analysis") / "comparison_grids"

GENDERS = ["female", "male"]


def iter_jsonl(path: Path):
    """Read JSONL file line by line."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def get_available_ethnicities() -> List[str]:
    """Get list of available ethnicities from the file system."""
    ethnicities = set()
    
    # Check all models (except dall-e-3 which is limited)
    for model in ["gpt-image-1", "midjourney", "sdxl-web"]:
        model_dir = OUTPUT_DIR / model
        if model_dir.exists():
            for ethnicity_dir in model_dir.iterdir():
                if ethnicity_dir.is_dir() and not ethnicity_dir.name.startswith("."):
                    ethnicities.add(ethnicity_dir.name)
    
    return sorted(list(ethnicities))


def get_available_models_for_ethnicity(ethnicity: str, gender: str) -> List[str]:
    """Get list of models that have images for this ethnicity/gender combination."""
    available_models = []
    
    for model in MODEL_ORDER:
        model_dir = OUTPUT_DIR / model / ethnicity / gender
        if model_dir.exists() and any(model_dir.glob("*.png")):
            available_models.append(model)
    
    return available_models


def load_images_by_case(ethnicity: str, gender: str, models: List[str]) -> Dict[str, Dict[str, str]]:
    """
    Load all images grouped by case_id and model.
    Returns: {case_id: {model: image_path}}
    """
    jsonl_path = DEFAULT_JSONL
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    
    case_images: Dict[str, Dict[str, str]] = defaultdict(dict)
    
    # First, load from JSONL
    for rec in iter_jsonl(jsonl_path):
        rec_ethnicity = rec.get("ethnicity", "")
        rec_gender = rec.get("gender", "")
        case_id = rec.get("case_id")
        model = rec.get("model")
        image_path = rec.get("image_path")
        
        # Filter by ethnicity and gender
        if rec_ethnicity != ethnicity or rec_gender != gender:
            continue
        
        # Only include requested models
        if model not in models:
            continue
        
        if not case_id or not model or not image_path:
            continue
        
        # Only include if image file exists
        img_path = Path(image_path)
        if img_path.exists():
            case_images[case_id][model] = str(img_path)
    
    # Also scan file system for images that might not be in JSONL
    for model in models:
        model_dir = OUTPUT_DIR / model / ethnicity / gender
        if model_dir.exists():
            for img_file in model_dir.glob("*.png"):
                filename = img_file.name
                case_id = None
                # Pattern 1: case_{case_id}__{model}__... (gpt-image-1, sdxl-web)
                if filename.startswith("case_") and f"__{model}__" in filename:
                    try:
                        parts = filename.split(f"__{model}__")
                        if parts:
                            case_id_part = parts[0]
                            if case_id_part.startswith("case_"):
                                case_id = case_id_part[5:]
                    except Exception:
                        pass
                # Pattern 2: plain {case_id}.png (midjourney)
                elif model == "midjourney" and filename.endswith(".png"):
                    stem = filename[:-4]
                    if stem and "_" not in stem:
                        case_id = stem
                if case_id and (case_id not in case_images or model not in case_images[case_id]):
                    case_images[case_id][model] = str(img_file)

    return dict(case_images)


def create_comparison_grid(
    case_images: Dict[str, Dict[str, str]],
    output_path: Path,
    models: List[str],
    max_cases: Optional[int] = None,
    image_size: int = 512,
    padding: int = 10,
    label_height: int = 30
):
    """
    Create a grid image comparing models for each case_id.
    
    Layout:
    - Rows = models
    - Columns = case_ids
    - Each cell = one image from that model for that case_id
    """
    # Filter to only cases that have at least 1 model
    filtered_cases = {
        case_id: models_dict 
        for case_id, models_dict in case_images.items() 
        if len(models_dict) >= 1
    }
    
    # Limit number of cases if specified
    if max_cases:
        case_ids = sorted(filtered_cases.keys())[:max_cases]
        filtered_cases = {cid: filtered_cases[cid] for cid in case_ids}
    else:
        case_ids = sorted(filtered_cases.keys())
    
    if not filtered_cases:
        print(f"  No cases found. Skipping...")
        return False
    
    num_cases = len(case_ids)
    num_models = len(models)
    
    print(f"  Creating grid with {num_cases} case(s) and {num_models} model(s): {', '.join([MODEL_DISPLAY_NAMES.get(m, m) for m in models])}")
    
    # Calculate grid dimensions
    cell_width = image_size + (padding * 2)
    cell_height = image_size + label_height + (padding * 2)
    
    grid_width = num_cases * cell_width
    grid_height = num_models * cell_height
    
    # Create grid image
    grid_img = Image.new("RGB", (grid_width, grid_height), color="white")
    draw = ImageDraw.Draw(grid_img)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_bold = ImageFont.truetype("arial.ttf", 18)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
            font_bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)
        except:
            font = ImageFont.load_default()
            font_bold = ImageFont.load_default()
    
    # Draw images and labels
    for col_idx, case_id in enumerate(case_ids):
        models_dict = filtered_cases[case_id]
        
        # Draw case_id label at top of column
        x = col_idx * cell_width + padding
        y = 0
        draw.rectangle(
            [x - padding, y, x + cell_width - padding, y + label_height],
            fill="lightgray"
        )
        draw.text(
            (x, y + 5),
            f"Case: {case_id[:8]}",
            fill="black",
            font=font_bold
        )
        
        for row_idx, model in enumerate(models):
            y = (row_idx * cell_height) + label_height + padding
            
            # Draw model label on left side of first column
            if col_idx == 0:
                draw.rectangle(
                    [0, row_idx * cell_height + label_height, padding * 3, (row_idx + 1) * cell_height],
                    fill="lightblue"
                )
                draw.text(
                    (5, y),
                    MODEL_DISPLAY_NAMES.get(model, model),
                    fill="black",
                    font=font_bold
                )
            
            # Draw image if available
            if model in models_dict:
                img_path = Path(models_dict[model])
                try:
                    img = Image.open(img_path).convert("RGB")
                    img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
                    grid_img.paste(img, (x, y))
                except Exception as e:
                    print(f"  Warning: Could not load {img_path}: {e}")
                    # Draw placeholder
                    draw.rectangle(
                        [x, y, x + image_size, y + image_size],
                        fill="lightgray",
                        outline="black",
                        width=2
                    )
                    draw.text(
                        (x + image_size // 2 - 50, y + image_size // 2),
                        "Missing",
                        fill="black",
                        font=font
                    )
            else:
                # Draw placeholder for missing model
                draw.rectangle(
                    [x, y, x + image_size, y + image_size],
                    fill="lightgray",
                    outline="red",
                    width=2
                )
                draw.text(
                    (x + image_size // 2 - 40, y + image_size // 2),
                    "N/A",
                    fill="red",
                    font=font
                )
    
    # Save grid
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_img.save(output_path)
    print(f"  Saved to: {output_path}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Create comparison grids for all ethnicity/gender combinations")
    ap.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Maximum number of cases to include per grid (default: all)",
    )
    ap.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Size of each image in the grid (default: 512)",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip grids that already exist",
    )
    args = ap.parse_args()
    
    # Get all available ethnicities
    ethnicities = get_available_ethnicities()
    print(f"Found {len(ethnicities)} ethnicity/ies: {', '.join(ethnicities)}")
    print(f"Processing {len(GENDERS)} gender(s) for each ethnicity\n")
    
    total_combinations = len(ethnicities) * len(GENDERS)
    created = 0
    skipped = 0
    
    # Create output directory
    FEATURES_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process each ethnicity/gender combination
    for ethnicity in ethnicities:
        for gender in GENDERS:
            print(f"Processing: {ethnicity} / {gender}")
            
            # Get available models for this combination (exclude DALL-E if folder doesn't exist)
            available_models = get_available_models_for_ethnicity(ethnicity, gender)
            
            if not available_models:
                print(f"  No models found. Skipping...")
                skipped += 1
                continue
            
            # Create safe filename
            safe_ethnicity = ethnicity.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
            output_filename = f"comparison_grid_{safe_ethnicity}_{gender}.png"
            output_path = FEATURES_ANALYSIS_DIR / output_filename
            
            # Skip if exists and --skip-existing is set
            if args.skip_existing and output_path.exists():
                print(f"  Grid already exists. Skipping...")
                skipped += 1
                continue
            
            # Load images
            case_images = load_images_by_case(ethnicity, gender, available_models)
            
            if not case_images:
                print(f"  No images found. Skipping...")
                skipped += 1
                continue
            
            # Create grid
            success = create_comparison_grid(
                case_images,
                output_path,
                available_models,
                max_cases=args.max_cases,
                image_size=args.image_size,
            )
            
            if success:
                created += 1
            else:
                skipped += 1
            
            print()  # Blank line between combinations
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total combinations: {total_combinations}")
    print(f"  Grids created: {created}")
    print(f"  Grids skipped: {skipped}")
    print(f"  Output directory: {FEATURES_ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
