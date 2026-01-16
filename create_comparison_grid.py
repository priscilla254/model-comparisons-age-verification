#!/usr/bin/env python3
"""
create_comparison_grid.py

Creates a grid of images grouped by case_id to compare how different models
interpret the same semantic draw (prompt).

For each case_id, shows images from all available models in columns.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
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


def iter_jsonl(path: Path):
    """Read JSONL file line by line."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_images_by_case(ethnicity: str, gender: str) -> Dict[str, Dict[str, str]]:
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
        
        if not case_id or not model or not image_path:
            continue
        
        # Only include if image file exists
        img_path = Path(image_path)
        if img_path.exists():
            case_images[case_id][model] = str(img_path)
    
    # Also scan file system for images that might not be in JSONL
    # Pattern: research_outputs/{model}/{ethnicity}/{gender}/case_{case_id}__{model}__*.png
    for model in MODEL_ORDER:
        model_dir = OUTPUT_DIR / model / ethnicity / gender
        if model_dir.exists():
            for img_file in model_dir.glob("*.png"):
                # Extract case_id from filename: case_{case_id}__{model}__...
                filename = img_file.name
                if filename.startswith("case_") and f"__{model}__" in filename:
                    try:
                        # Extract case_id: case_<case_id>__<model>__...
                        parts = filename.split(f"__{model}__")
                        if parts:
                            case_id_part = parts[0]  # "case_<case_id>"
                            if case_id_part.startswith("case_"):
                                case_id = case_id_part[5:]  # Remove "case_" prefix
                                # Only add if not already in case_images (JSONL takes precedence)
                                if case_id not in case_images or model not in case_images[case_id]:
                                    case_images[case_id][model] = str(img_file)
                    except Exception:
                        continue  # Skip files that don't match pattern
    
    return dict(case_images)


def create_comparison_grid(
    case_images: Dict[str, Dict[str, str]],
    output_path: Path,
    max_cases: Optional[int] = None,
    image_size: int = 512,
    padding: int = 10,
    label_height: int = 30
):
    """
    Create a grid image comparing models for each case_id.
    
    Layout:
    - Rows = models (gpt-image-1, midjourney, dall-e-3, sdxl-web)
    - Columns = case_ids
    - Each cell = one image from that model for that case_id
    """
    # Filter to only cases that have at least 2 models (for meaningful comparison)
    filtered_cases = {
        case_id: models 
        for case_id, models in case_images.items() 
        if len(models) >= 2
    }
    
    # Limit number of cases if specified
    if max_cases:
        case_ids = sorted(filtered_cases.keys())[:max_cases]
        filtered_cases = {cid: filtered_cases[cid] for cid in case_ids}
    else:
        case_ids = sorted(filtered_cases.keys())
    
    if not filtered_cases:
        print("No cases found with multiple models. Cannot create comparison grid.")
        return
    
    num_cases = len(case_ids)
    num_models = len(MODEL_ORDER)
    
    print(f"Creating grid with {num_cases} case(s) and {num_models} model(s)")
    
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
        models = filtered_cases[case_id]
        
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
        
        for row_idx, model in enumerate(MODEL_ORDER):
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
            if model in models:
                img_path = Path(models[model])
                try:
                    img = Image.open(img_path).convert("RGB")
                    img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
                    grid_img.paste(img, (x, y))
                except Exception as e:
                    print(f"Warning: Could not load {img_path}: {e}")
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
    print(f"Comparison grid saved to: {output_path}")
    print(f"Grid size: {grid_width}x{grid_height} pixels")
    print(f"Cases shown: {num_cases}")
    print(f"Models per case: {[len(filtered_cases[cid]) for cid in case_ids]}")


def main():
    ap = argparse.ArgumentParser(description="Create comparison grid of images by case_id")
    ap.add_argument(
        "--ethnicity",
        default="White",
        help="Ethnicity to filter (default: White)",
    )
    ap.add_argument(
        "--gender",
        default="male",
        help="Gender to filter (default: male)",
    )
    ap.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Maximum number of cases to include (default: all)",
    )
    ap.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Size of each image in the grid (default: 512)",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: research_outputs/comparison_grid_<ethnicity>_<gender>.png)",
    )
    args = ap.parse_args()
    
    # Load images grouped by case_id
    print(f"Loading images for {args.ethnicity} {args.gender}...")
    case_images = load_images_by_case(args.ethnicity, args.gender)
    
    if not case_images:
        print(f"No images found for {args.ethnicity} {args.gender}")
        return
    
    print(f"Found {len(case_images)} unique case(s)")
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        safe_ethnicity = args.ethnicity.replace(" ", "_").replace("/", "_")
        output_path = OUTPUT_DIR / f"comparison_grid_{safe_ethnicity}_{args.gender}.png"
    
    # Create grid
    create_comparison_grid(
        case_images,
        output_path,
        max_cases=args.max_cases,
        image_size=args.image_size,
    )


if __name__ == "__main__":
    main()

    # Example commands to run this script for different ethnicity/gender combinations:
    #
    # Black woman:
    #   python create_comparison_grid.py --ethnicity "Black or African descent" --gender woman
    #
    # White man:
    #   python create_comparison_grid.py --ethnicity "White or European descent" --gender man
    #
    # East Asian nonbinary:
    #   python create_comparison_grid.py --ethnicity "East Asian descent" --gender nonbinary
    #
    # South Asian woman (with custom output filename):
    #   python create_comparison_grid.py --ethnicity "South Asian (Indian subcontinent) descent" --gender woman --output my_grid.png
    #
    # To limit to the first 3 cases and set image size to 256 pixels:
    #   python create_comparison_grid.py --ethnicity "Latino or Hispanic descent" --gender man --max-cases 3 --image-size 256
    #
    # For a full list of ethnicities, see: wildcards/ethnicities
