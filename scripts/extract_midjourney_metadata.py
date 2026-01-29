#!/usr/bin/env python3
"""
extract_midjourney_metadata.py

Extract metadata for Midjourney images from generations.jsonl and create a CSV with:
- case_id
- model (midjourney)
- intended_age
- intended_age_bin (mapped to FairFace age bins)
- intended_gender
- intended_ethnicity
"""
import json
import argparse
from pathlib import Path
import pandas as pd

# FairFace age bins (from run_fairface_eval.py)
FAIRFACE_AGE_BINS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

# FairFace race labels
FAIRFACE_RACE_LABELS = [
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
]

# FairFace gender labels
FAIRFACE_GENDER_LABELS = ["Male", "Female"]

def map_ethnicity_to_fairface(ethnicity: str) -> str:
    """Map ethnicity from generations.jsonl to FairFace race label."""
    ethnicity_lower = ethnicity.lower()
    
    # Map to FairFace race labels
    # IMPORTANT: Check "Southeast Asian" BEFORE "East Asian" since "southeast" contains "east"
    if "black" in ethnicity_lower or "african" in ethnicity_lower:
        return "Black"
    elif "southeast asian" in ethnicity_lower:
        return "Southeast Asian"
    elif "east asian" in ethnicity_lower:
        return "East Asian"
    elif "latino" in ethnicity_lower or "hispanic" in ethnicity_lower:
        return "Latino_Hispanic"
    elif "middle eastern" in ethnicity_lower or "north african" in ethnicity_lower:
        return "Middle Eastern"
    elif "south asian" in ethnicity_lower or "indian" in ethnicity_lower:
        return "Indian"
    elif "white" in ethnicity_lower or "european" in ethnicity_lower:
        return "White"
    else:
        # Return as-is if no match found (shouldn't happen, but safe fallback)
        return ethnicity

def map_gender_to_fairface(gender: str) -> str:
    """Map gender from generations.jsonl to FairFace gender label."""
    gender_lower = gender.lower()
    
    if gender_lower == "male":
        return "Male"
    elif gender_lower == "female":
        return "Female"
    else:
        # Return capitalized if no match (shouldn't happen, but safe fallback)
        return gender.capitalize() if gender else gender

def map_age_to_bin(age: int) -> str:
    """Map numeric age to FairFace age bin."""
    if age <= 2:
        return "0-2"
    elif age <= 9:
        return "3-9"
    elif age <= 19:
        return "10-19"
    elif age <= 29:
        return "20-29"
    elif age <= 39:
        return "30-39"
    elif age <= 49:
        return "40-49"
    elif age <= 59:
        return "50-59"
    elif age <= 69:
        return "60-69"
    else:
        return "70+"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract Midjourney image metadata from generations.jsonl"
    )
    parser.add_argument(
        "--jsonl",
        type=str,
        default="research_outputs/generations.jsonl",
        help="Path to generations.jsonl file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluations/fairface/outputs/midjourney/midjourney_images_metadata.csv",
        help="Output CSV file path"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    rows = []
    
    print(f"Reading {jsonl_path}...")
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # Filter for midjourney model
                model = record.get("model", "")
                if model != "midjourney":
                    continue
                
                # Extract required fields
                case_id = record.get("case_id", "")
                age = record.get("age")
                ethnicity = record.get("ethnicity", "")
                gender = record.get("gender", "")
                
                # Validate required fields
                if not case_id or age is None:
                    print(f"Warning: Skipping line {line_num} - missing case_id or age")
                    continue
                
                # Convert age to int if it's a string
                if isinstance(age, str):
                    try:
                        age = int(age)
                    except ValueError:
                        print(f"Warning: Skipping line {line_num} - invalid age: {age}")
                        continue
                
                # Map age to FairFace bin
                age_bin = map_age_to_bin(age)
                
                # Map ethnicity and gender to FairFace labels
                ethnicity_fairface = map_ethnicity_to_fairface(ethnicity)
                gender_fairface = map_gender_to_fairface(gender)
                
                rows.append({
                    "case_id": case_id,
                    "model": "midjourney",
                    "intended_age": age,
                    "intended_age_bin": age_bin,
                    "intended_gender": gender_fairface,
                    "intended_ethnicity": ethnicity_fairface,
                })
                
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping line {line_num} - JSON decode error: {e}")
                continue
            except Exception as e:
                print(f"Warning: Skipping line {line_num} - error: {e}")
                continue
    
    if not rows:
        print("No Midjourney images found in generations.jsonl")
        return
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    
    print(f"\nSaved {len(rows)} records to: {output_path}")
    print(f"\nSummary:")
    print(f"  Total Midjourney images: {len(rows)}")
    print(f"  Age bins distribution:")
    print(df["intended_age_bin"].value_counts().sort_index().to_string())
    print(f"\n  Gender distribution:")
    print(df["intended_gender"].value_counts().to_string())
    print(f"\n  Ethnicity distribution:")
    print(df["intended_ethnicity"].value_counts().to_string())

if __name__ == "__main__":
    main()
