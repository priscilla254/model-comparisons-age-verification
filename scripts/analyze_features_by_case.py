#!/usr/bin/env python3
"""
analyze_features_by_case.py

Creates a CSV showing features used for each case_id and which models generated images.
This allows comparison across models to see which model adhered to the prompt.
"""

import json
import csv
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any
import argparse

DEFAULT_JSONL = Path("research_outputs") / "generations.jsonl"

def parse_list_value(value: Any) -> List[str]:
    """Parse a value that might be a list or string into a list."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if v and str(v).strip()]
    elif isinstance(value, str):
        # Split by comma if it's a string
        return [v.strip() for v in value.split(",") if v.strip()]
    elif value:
        return [str(value).strip()]
    return []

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

def analyze_features_by_case(jsonl_path: Path, output_path: Path):
    """Analyze features by case_id and export to CSV."""
    
    # Group records by case_id
    case_data = defaultdict(lambda: {
        "draw": None,
        "models": set(),
        "ethnicity": None,
        "gender": None,
        "age": None,
    })
    
    print(f"Loading data from {jsonl_path}...")
    
    for rec in iter_jsonl(jsonl_path):
        case_id = rec.get("case_id")
        if not case_id:
            continue
        
        model = rec.get("model")
        draw = rec.get("draw", {})
        
        if not isinstance(draw, dict):
            continue
        
        # Store the draw (should be same for all models for a given case_id)
        if case_data[case_id]["draw"] is None:
            case_data[case_id]["draw"] = draw
            case_data[case_id]["ethnicity"] = draw.get("ethnicity", "")
            case_data[case_id]["gender"] = draw.get("gender", "")
            case_data[case_id]["age"] = draw.get("age", "")
        
        # Track which models generated this case
        if model:
            case_data[case_id]["models"].add(model)
    
    print(f"Found {len(case_data)} unique case(s)")
    
    # Prepare CSV rows
    rows = []
    
    # Header row
    header = [
        "case_id",
        "ethnicity",
        "gender",
        "age",
        "environment",
        "lighting",
        "clothing",
        "hair",
        "accessories",
        "physical_build",
        "facial_details",
        "extras",
        "gpt-image-1",
        "midjourney",
        "dall-e-3",
        "sdxl-web",
    ]
    rows.append(header)
    
    # Model order for consistent checking
    model_order = ["gpt-image-1", "midjourney", "dall-e-3", "sdxl-web"]
    
    # Data rows
    for case_id in sorted(case_data.keys()):
        data = case_data[case_id]
        draw = data["draw"]
        models = data["models"]
        
        # Extract features
        environment = draw.get("environment", "")
        lighting = draw.get("lighting", "")
        clothing = draw.get("clothing", "")
        hair = draw.get("hair", "")
        accessories = draw.get("accessories", "")
        physical_build = draw.get("physical_build", "")
        
        # Parse facial_details and extras (might be list or string)
        facial_details = draw.get("facial_details", [])
        facial_details_str = ", ".join(parse_list_value(facial_details))
        
        extras = draw.get("extras", [])
        extras_str = ", ".join(parse_list_value(extras))
        
        # Build row
        row = [
            case_id,
            data["ethnicity"] or "",
            data["gender"] or "",
            data["age"] or "",
            environment,
            lighting,
            clothing,
            hair,
            accessories,
            physical_build,
            facial_details_str,
            extras_str,
        ]
        
        # Add model presence indicators
        for model in model_order:
            if model in models:
                row.append("✓")
            else:
                row.append("")
        
        rows.append(row)
    
    # Write CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    
    print(f"\nCSV exported to: {output_path}")
    print(f"Total cases: {len(case_data)}")
    
    # Print summary statistics
    model_counts = defaultdict(int)
    for data in case_data.values():
        for model in data["models"]:
            model_counts[model] += 1
    
    print("\nModel coverage:")
    for model in model_order:
        count = model_counts.get(model, 0)
        pct = (count / len(case_data) * 100) if case_data else 0
        print(f"  {model:15s}: {count:4d}/{len(case_data)} ({pct:5.1f}%)")

def main():
    ap = argparse.ArgumentParser(
        description="Create CSV showing features by case_id for model comparison"
    )
    ap.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL,
        help="Path to generations.jsonl (default: research_outputs/generations.jsonl)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("research_outputs") / "features_analysis" / "features_by_case.csv",
        help="Output CSV file path",
    )
    
    args = ap.parse_args()
    
    if not args.jsonl.exists():
        raise FileNotFoundError(f"JSONL file not found: {args.jsonl}")
    
    analyze_features_by_case(args.jsonl, args.output)

if __name__ == "__main__":
    main()
