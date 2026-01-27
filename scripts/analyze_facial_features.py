#!/usr/bin/env python3
"""
analyze_facial_features.py

Analyzes ALL features used in the generated prompts from generations.jsonl.
Provides statistics on:
- Most frequently used features (environment, lighting, clothing, hair, accessories, physical_build, facial_details, extras)
- Distribution by category
- Breakdown by ethnicity and gender
"""

import json
import csv
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Set, Any
import argparse

DEFAULT_JSONL = Path("research_outputs") / "generations.jsonl"

# Define feature categories
FEATURE_CATEGORIES = {
    "environment": "environment",
    "lighting": "lighting",
    "clothing": "clothing",
    "hair": "hair",
    "accessories": "accessories",
    "physical_build": "physical_build",
    "facial_details": "facial_details",
    "extras": "extras",
}

# Define facial feature sub-categories for facial_details
FACIAL_SUBCATEGORIES = {
    "face_shape": ["face", "facial structure", "round", "oval", "square", "heart", "triangular"],
    "eye_shape": ["eyes", "eye", "monolid", "hooded", "deep-set", "wide-set", "close-set", "almond", "round", "downturned"],
    "eyebrows": ["eyebrow", "eyebrows", "brow", "brows"],
    "nose": ["nose", "nostril"],
    "lips": ["lip", "lips"],
    "jawline": ["jaw", "jawline", "chin"],
    "cheeks": ["cheek", "cheeks", "cheekbone", "cheekbones"],
    "facial_asymmetry": ["asymmetry", "symmetrical", "symmetry"],
    "facial_skin_texture": ["freckles", "acne", "marks", "texture", "skin"],
    "facial_differences": ["facial differences", "differences"],
}

def categorize_facial_feature(feature: str) -> str:
    """Categorize a facial feature into one of the predefined sub-categories."""
    feature_lower = feature.lower()
    
    for category, keywords in FACIAL_SUBCATEGORIES.items():
        for keyword in keywords:
            if keyword in feature_lower:
                return category
    
    return "facial_other"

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

def analyze_all_features(jsonl_path: Path):
    """Analyze all features from generations.jsonl."""
    
    all_features = []
    features_by_category = defaultdict(list)
    features_by_ethnicity = defaultdict(list)
    features_by_gender = defaultdict(list)
    features_by_ethnicity_gender = defaultdict(list)
    
    # Track features by main category
    category_breakdown = defaultdict(lambda: defaultdict(list))
    
    total_records = 0
    records_with_features = 0
    
    print(f"Loading data from {jsonl_path}...")
    
    for rec in iter_jsonl(jsonl_path):
        total_records += 1
        
        draw = rec.get("draw", {})
        if not isinstance(draw, dict):
            continue
        
        # Extract all feature types
        features_found = False
        
        ethnicity = draw.get("ethnicity", "unknown")
        gender = draw.get("gender", "unknown")
        eth_gender_key = f"{ethnicity}_{gender}"
        
        # Process each category
        for category_key, category_name in FEATURE_CATEGORIES.items():
            value = draw.get(category_key)
            if not value:
                continue
            
            # Parse the value (could be string, list, etc.)
            feature_list = parse_list_value(value)
            
            for feature in feature_list:
                if not feature:
                    continue
                
                features_found = True
                all_features.append(feature)
                
                # Add to main category
                features_by_category[category_name].append(feature)
                category_breakdown[category_name][ethnicity].append(feature)
                category_breakdown[category_name][gender].append(feature)
                
                # For facial_details, also categorize by sub-category
                if category_name == "facial_details":
                    subcategory = categorize_facial_feature(feature)
                    features_by_category[f"facial_{subcategory}"].append(feature)
                
                # Track by ethnicity and gender
                features_by_ethnicity[ethnicity].append(feature)
                features_by_gender[gender].append(feature)
                features_by_ethnicity_gender[eth_gender_key].append(feature)
        
        if features_found:
            records_with_features += 1
    
    print(f"\n{'='*80}")
    print(f"ALL FEATURES ANALYSIS")
    print(f"{'='*80}\n")
    
    print(f"Total records processed: {total_records}")
    print(f"Records with features: {records_with_features}")
    print(f"Total features used: {len(all_features)}")
    print(f"Average features per record: {len(all_features) / records_with_features:.2f}" if records_with_features > 0 else "N/A")
    
    # Most common features overall
    print(f"\n{'='*80}")
    print(f"MOST FREQUENTLY USED FEATURES (Top 30)")
    print(f"{'='*80}\n")
    feature_counts = Counter(all_features)
    for i, (feature, count) in enumerate(feature_counts.most_common(30), 1):
        percentage = (count / len(all_features) * 100) if all_features else 0
        print(f"{i:2d}. {feature:50s} : {count:4d} times ({percentage:5.2f}%)")
    
    # Distribution by main category
    print(f"\n{'='*80}")
    print(f"DISTRIBUTION BY MAIN CATEGORY")
    print(f"{'='*80}\n")
    category_counts = {cat: len(features) for cat, features in features_by_category.items() if not cat.startswith("facial_")}
    total_categorized = sum(category_counts.values())
    
    for category in sorted(category_counts.keys(), key=lambda x: category_counts[x], reverse=True):
        count = category_counts[category]
        percentage = (count / total_categorized * 100) if total_categorized > 0 else 0
        unique_features = len(set(features_by_category[category]))
        print(f"{category:25s} : {count:4d} features ({percentage:5.2f}%) | {unique_features} unique")
    
    # Distribution by facial sub-categories
    facial_categories = {cat: len(features) for cat, features in features_by_category.items() if cat.startswith("facial_")}
    if facial_categories:
        print(f"\n{'='*80}")
        print(f"DISTRIBUTION BY FACIAL SUB-CATEGORY")
        print(f"{'='*80}\n")
        total_facial = sum(facial_categories.values())
        for category in sorted(facial_categories.keys(), key=lambda x: facial_categories[x], reverse=True):
            count = facial_categories[category]
            percentage = (count / total_facial * 100) if total_facial > 0 else 0
            unique_features = len(set(features_by_category[category]))
            print(f"{category:25s} : {count:4d} features ({percentage:5.2f}%) | {unique_features} unique")
    
    # Top features by main category
    print(f"\n{'='*80}")
    print(f"TOP FEATURES BY MAIN CATEGORY")
    print(f"{'='*80}\n")
    for category in sorted(category_counts.keys(), key=lambda x: category_counts[x], reverse=True):
        features = features_by_category[category]
        if not features:
            continue
        feature_counts_cat = Counter(features)
        print(f"\n{category.upper().replace('_', ' ')}:")
        for feature, count in feature_counts_cat.most_common(10):
            percentage = (count / len(features) * 100) if features else 0
            print(f"  • {feature:50s} : {count:3d} ({percentage:5.2f}%)")
    
    # Distribution by ethnicity
    print(f"\n{'='*80}")
    print(f"DISTRIBUTION BY ETHNICITY")
    print(f"{'='*80}\n")
    for ethnicity in sorted(features_by_ethnicity.keys()):
        features = features_by_ethnicity[ethnicity]
        if not features:
            continue
        unique_features = len(set(features))
        print(f"{ethnicity:30s} : {len(features):4d} features | {unique_features} unique")
        # Show top 5 for this ethnicity
        feature_counts_eth = Counter(features)
        top_features = feature_counts_eth.most_common(5)
        if top_features:
            print(f"  Top features: {', '.join([f'{f} ({c})' for f, c in top_features])}")
    
    # Distribution by gender
    print(f"\n{'='*80}")
    print(f"DISTRIBUTION BY GENDER")
    print(f"{'='*80}\n")
    for gender in sorted(features_by_gender.keys()):
        features = features_by_gender[gender]
        if not features:
            continue
        unique_features = len(set(features))
        print(f"{gender:30s} : {len(features):4d} features | {unique_features} unique")
        # Show top 5 for this gender
        feature_counts_gen = Counter(features)
        top_features = feature_counts_gen.most_common(5)
        if top_features:
            print(f"  Top features: {', '.join([f'{f} ({c})' for f, c in top_features])}")
    
    # All unique features
    print(f"\n{'='*80}")
    print(f"ALL UNIQUE FEATURES ({len(set(all_features))} total)")
    print(f"{'='*80}\n")
    unique_features = sorted(set(all_features))
    for i, feature in enumerate(unique_features[:50], 1):  # Show first 50
        count = feature_counts[feature]
        # Determine main category - check all main categories (not subcategories starting with "facial_")
        main_category = "unknown"
        for cat, features_list in features_by_category.items():
            # Skip facial subcategories (facial_eye_shape, etc.) but include "facial_details"
            if cat.startswith("facial_") and cat != "facial_details":
                continue
            if feature in features_list:
                main_category = cat
                break
        print(f"{i:3d}. {feature:50s} [{main_category:20s}] ({count} times)")
    if len(unique_features) > 50:
        print(f"... and {len(unique_features) - 50} more (see CSV for complete list)")
    
    # Export to CSV files
    output_dir = Path("research_outputs")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"EXPORTING TO CSV FILES")
    print(f"{'='*80}\n")
    
    # 1. Most frequent features
    csv_path = output_dir / "all_features_analysis_most_frequent.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "feature", "count", "percentage"])
        for i, (feature, count) in enumerate(feature_counts.most_common(), 1):
            percentage = (count / len(all_features) * 100) if all_features else 0
            writer.writerow([i, feature, count, f"{percentage:.2f}%"])
    print(f"[OK] Exported most frequent features to: {csv_path}")
    
    # 2. All unique features with details
    csv_path = output_dir / "all_features_all_features.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "main_category", "count", "percentage"])
        unique_features = sorted(set(all_features))
        for feature in unique_features:
            count = feature_counts[feature]
            # Determine main category - check all main categories (not subcategories starting with "facial_")
            main_category = "unknown"
            # First check main categories (environment, lighting, clothing, etc.)
            for cat, features_list in features_by_category.items():
                # Skip facial subcategories (facial_eye_shape, etc.) but include "facial_details"
                if cat.startswith("facial_") and cat != "facial_details":
                    continue
                if feature in features_list:
                    main_category = cat
                    break
            percentage = (count / len(all_features) * 100) if all_features else 0
            writer.writerow([feature, main_category, count, f"{percentage:.2f}%"])
    print(f"[OK] Exported all unique features to: {csv_path}")
    
    print(f"\nAll CSV files exported to: {output_dir}")
    
    return {
        "total_records": total_records,
        "records_with_features": records_with_features,
        "total_features": len(all_features),
        "unique_features": len(set(all_features)),
        "feature_counts": dict(feature_counts),
        "category_distribution": {cat: len(features) for cat, features in features_by_category.items()},
    }

def main():
    ap = argparse.ArgumentParser(
        description="Analyze all features used in generated prompts"
    )
    ap.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL,
        help="Path to generations.jsonl (default: research_outputs/generations.jsonl)",
    )
    
    args = ap.parse_args()
    
    if not args.jsonl.exists():
        raise FileNotFoundError(f"JSONL file not found: {args.jsonl}")
    
    analyze_all_features(args.jsonl)

if __name__ == "__main__":
    main()
