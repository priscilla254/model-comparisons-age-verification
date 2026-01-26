import argparse
import csv
import re
import subprocess
from pathlib import Path

# ---- Regex to extract Unified Quality Score from OFIQ output ----
# OFIQ outputs CSV format, so we parse the UnifiedQualityScore column
RE_UQS = re.compile(r"UnifiedQualityScore[^;]*;([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

def extract_case_id(path_str: str) -> str:
    """Extract case_id from filename like: case_ab12cd34ef__sdxl-web__..."""
    m = re.search(r"case_([0-9a-f]{10})__", path_str, re.IGNORECASE)
    return m.group(1) if m else ""

def run_ofiq(ofiq_exe: Path, config: Path, img: Path) -> dict:
    """Run OFIQ on a single image and extract Unified Quality Score."""
    cmd = [str(ofiq_exe), "-c", str(config), "-i", str(img)]
    
    try:
        p = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True,
            timeout=60  # 60 second timeout per image
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": 0,
            "uqs": "",
            "error": "Timeout after 60 seconds"
        }

    if p.returncode != 0:
        error_msg = (p.stderr or p.stdout or "").strip()
        # Truncate long error messages
        if len(error_msg) > 300:
            error_msg = error_msg[:300] + "..."
        return {
            "ok": 0,
            "uqs": "",
            "error": error_msg
        }

    out = p.stdout or ""
    
    # OFIQ outputs CSV, look for UnifiedQualityScore column
    # Format: Filename;UnifiedQualityScore;BackgroundUniformity;...
    # We need to find the UnifiedQualityScore value (second column after filename)
    lines = out.strip().split('\n')
    uqs = ""
    
    # Look for the data line (not the header)
    for line in lines:
        if line.startswith("Filename;") or not line.strip():
            continue  # Skip header and empty lines
        # Split by semicolon and get the UnifiedQualityScore column (index 1)
        parts = line.split(';')
        if len(parts) > 1:
            # The UnifiedQualityScore is in the second column (index 1)
            uqs = parts[1].strip()
            break
    
    # Fallback: try regex if CSV parsing didn't work
    if not uqs:
        m = RE_UQS.search(out)
        if m:
            uqs = m.group(1)

    return {
        "ok": 1 if uqs else 0,
        "uqs": uqs,
        "error": "" if uqs else "Could not extract UQS from output"
    }

def main():
    # Default paths relative to script location
    ofiq_dir = Path(__file__).parent
    project_root = ofiq_dir.parent.parent
    default_ofiq_exe = ofiq_dir / "OFIQ-Project" / "install_x86_64" / "Release" / "bin" / "OFIQSampleApp.exe"
    default_config = ofiq_dir / "OFIQ-Project" / "data" / "ofiq_config.jaxn"
    default_input_dir = project_root / "research_outputs"
    default_out_csv = ofiq_dir / "ofiq_results.csv"
    
    ap = argparse.ArgumentParser(
        description="Run OFIQ quality assessment on images in research_outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Process all images in research_outputs
  python run_ofiq_eval.py
  
  # Process specific model/ethnicity/gender folder
  python run_ofiq_eval.py --input_dir research_outputs/sdxl-web/White/female
  
  # Custom output location
  python run_ofiq_eval.py --out_csv results/my_results.csv
        """
    )
    ap.add_argument(
        "--ofiq_exe", 
        type=Path,
        default=default_ofiq_exe,
        help=f"Path to OFIQSampleApp.exe (default: {default_ofiq_exe})"
    )
    ap.add_argument(
        "--config", 
        type=Path,
        default=default_config,
        help=f"Path to ofiq_config.jaxn (default: {default_config})"
    )
    ap.add_argument(
        "--input_dir", 
        type=Path,
        default=default_input_dir,
        help=f"Folder of images to score (default: {default_input_dir})"
    )
    ap.add_argument(
        "--out_csv", 
        type=Path,
        default=default_out_csv,
        help=f"Where to write CSV (default: {default_out_csv})"
    )
    ap.add_argument(
        "--glob", 
        default="**/*.png", 
        help="Glob pattern for images (default: **/*.png)"
    )
    ap.add_argument(
        "--extensions",
        nargs="+",
        default=["png", "jpg", "jpeg", "webp"],
        help="Image file extensions to process (default: png jpg jpeg webp)"
    )
    args = ap.parse_args()

    # Resolve paths
    ofiq_exe = args.ofiq_exe.resolve()
    config = args.config.resolve()
    input_dir = args.input_dir.resolve()
    out_csv = args.out_csv.resolve()

    # Validate paths
    if not ofiq_exe.exists():
        raise FileNotFoundError(f"OFIQ executable not found: {ofiq_exe}")
    if not config.exists():
        raise FileNotFoundError(f"Config file not found: {config}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Collect all image files
    img_paths = []
    for ext in args.extensions:
        pattern = f"**/*.{ext}"
        img_paths.extend(sorted(input_dir.glob(pattern)))
        # Also try uppercase extensions
        pattern_upper = f"**/*.{ext.upper()}"
        img_paths.extend(sorted(input_dir.glob(pattern_upper)))
    
    # Remove duplicates and sort
    img_paths = sorted(set(img_paths))
    
    if not img_paths:
        print(f"Warning: No images found in {input_dir} with pattern {args.glob}")
        return

    print(f"Found {len(img_paths)} images to process")
    print(f"OFIQ executable: {ofiq_exe}")
    print(f"Config: {config}")
    print(f"Input directory: {input_dir}")
    print(f"Output CSV: {out_csv}")
    print()

    # Create output directory if needed
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["image_path", "case_id", "ok", "uqs", "error"]
    
    processed = 0
    errors = 0
    
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for i, img in enumerate(img_paths, 1):
            print(f"[{i}/{len(img_paths)}] Processing: {img.name}...", end=" ", flush=True)
            
            r = run_ofiq(ofiq_exe, config, img)
            
            if r["ok"]:
                print(f"[OK] UQS={r['uqs']}")
            else:
                print(f"[ERROR] {r['error']}")
                errors += 1
            
            w.writerow({
                "image_path": str(img.relative_to(project_root)) if img.is_relative_to(project_root) else str(img),
                "case_id": extract_case_id(str(img)),
                **r
            })
            
            processed += 1

    print()
    print(f"=" * 60)
    print(f"Done! Processed {processed} images ({errors} errors)")
    print(f"Results written to: {out_csv}")
    print(f"=" * 60)

if __name__ == "__main__":
    main()
