# OFIQ Evaluation

This folder contains all OFIQ (Open Source Face Image Quality) related files for assessing the quality of generated face images.

## What is OFIQ?

OFIQ is a C++ library that evaluates face image quality using ISO/IEC 29794-5 standards. It provides a **Unified Quality Score (UQS)** ranging from 0-100, where higher scores indicate better quality. The score considers factors such as:

- Face detection and alignment quality
- Image sharpness and resolution
- Lighting conditions
- Background uniformity
- Facial pose and orientation
- Overall image quality metrics

## Structure

```
evaluations/
└── OFIQ/
    ├── OFIQ-Project/           # OFIQ C++ library and build files
    │   ├── install_x86_64/      # Built executables and libraries
    │   │   └── Release/
    │   │       └── bin/
    │   │           └── OFIQSampleApp.exe
    │   ├── data/                # Configuration and model files
    │   │   └── ofiq_config.jaxn
    │   ├── scripts/             # Build scripts
    │   └── ...
    ├── run_ofiq_eval.py         # Main evaluation script
    ├── run_ofiq_eval.bat        # Batch script wrapper for Windows
    ├── README.md                # This file
    └── ofiq_results.csv         # Output CSV (default location)
```

**Note**: The OFIQ C++ executable and config file are located within this folder:
- Executable: `evaluations/OFIQ/OFIQ-Project/install_x86_64/Release/bin/OFIQSampleApp.exe`
- Config: `evaluations/OFIQ/OFIQ-Project/data/ofiq_config.jaxn`

## Usage

### Process all images in research_outputs

```bash
python evaluations/OFIQ/run_ofiq_eval.py
```

### Process specific model folder

```bash
python evaluations/OFIQ/run_ofiq_eval.py --input_dir research_outputs/gpt-image-1
```

### Process specific model/ethnicity/gender folder

```bash
python evaluations/OFIQ/run_ofiq_eval.py --input_dir research_outputs/gpt-image-1/White/female
```

### Custom output location

```bash
python evaluations/OFIQ/run_ofiq_eval.py --out_csv evaluations/OFIQ/outputs/gpt-image-1/ofiq_results.csv
```

### Real datasets (e.g. London Faces)

Real face image datasets live under `research_outputs/real_datasets/`. To run OFIQ on London Faces and write results to the same output structure as other models:

**Bash (from project root):**
```bash
python evaluations/OFIQ/run_ofiq_eval.py \
  --input_dir research_outputs/real_datasets/london_faces \
  --out_csv evaluations/OFIQ/outputs/london_faces/ofiq_results.csv
```

**PowerShell:**
```powershell
python evaluations/OFIQ/run_ofiq_eval.py --input_dir research_outputs/real_datasets/london_faces --out_csv evaluations/OFIQ/outputs/london_faces/ofiq_results.csv
```

Run from project root. Results will be written to `evaluations/OFIQ/outputs/london_faces/ofiq_results.csv` (create the folder if needed).

### Using the batch script (Windows)

```cmd
REM Process all images
evaluations\OFIQ\run_ofiq_eval.bat

REM Process specific folder
evaluations\OFIQ\run_ofiq_eval.bat --folder "gpt-image-1/White/female"
```

## Arguments

- `--ofiq_exe`: Path to `OFIQSampleApp.exe` (default: `evaluations/OFIQ/OFIQ-Project/install_x86_64/Release/bin/OFIQSampleApp.exe`)
- `--config`: Path to `ofiq_config.jaxn` (default: `evaluations/OFIQ/OFIQ-Project/data/ofiq_config.jaxn`)
- `--input_dir`: Folder of images to score (default: `research_outputs/`)
- `--out_csv`: Where to write CSV results (default: `evaluations/OFIQ/ofiq_results.csv`)
- `--extensions`: Image file extensions to process (default: `png jpg jpeg webp`)

## Output

The script generates a CSV file with quality scores for each processed image.

### CSV Output Columns

The output CSV file contains the following columns:

#### Always Present:
- **`image_path`**: Relative path to the image file (from project root)
- **`case_id`**: Unique case identifier extracted from image filename (e.g., `case_3f2cb72eca__...` → `3f2cb72eca`)
- **`ok`**: Binary indicator (0 or 1) - whether OFIQ successfully processed the image
- **`uqs`**: Unified Quality Score (0-100, higher is better) - only present when `ok=1`
- **`error`**: Error message if processing failed - only present when `ok=0`

### Example Output

```csv
image_path,case_id,ok,uqs,error
research_outputs/gpt-image-1/White/female/case_3f2cb72eca__gpt-image-1__20260116_105538__d9cd296c.png,3f2cb72eca,1,85.3,
research_outputs/gpt-image-1/White/female/case_4a5b6c7d8e__gpt-image-1__20260116_105540__e1f2a3b4c.png,4a5b6c7d8e,1,72.1,
research_outputs/gpt-image-1/White/female/case_9f8e7d6c5b__gpt-image-1__20260116_105542__f5g6h7i8j.png,9f8e7d6c5b,0,,Timeout after 60 seconds
```

## How It Works

### 1. Image Discovery
The script recursively searches the input directory for image files matching the specified extensions (`.png`, `.jpg`, `.jpeg`, `.webp` by default).

### 2. OFIQ Execution
For each image, the script:
- Calls `OFIQSampleApp.exe` with the image path and config file
- Captures the CSV output from the executable
- Parses the output to extract the Unified Quality Score

### 3. Output Parsing
OFIQ outputs a CSV format like:
```
Filename;UnifiedQualityScore;BackgroundUniformity;...
image.png;85.3;0.92;...
```

The script extracts the `UnifiedQualityScore` value (second column) from the data line.

### 4. Error Handling
- **Timeout**: If OFIQ takes longer than 60 seconds per image, it's marked as failed
- **Process errors**: If the executable returns a non-zero exit code, the error message is captured
- **Parse errors**: If the UQS cannot be extracted from the output, it's marked as failed

### 5. Case ID Extraction
The script extracts `case_id` from filenames using regex pattern:
- Pattern: `case_([0-9a-f]{10})__`
- Example: `case_3f2cb72eca__gpt-image-1__...` → `3f2cb72eca`

### 6. CSV Writing
Results are written incrementally to the output CSV file, so progress is saved even if the script is interrupted.

## Performance

- **Processing time**: Approximately 1-5 seconds per image (depends on image size and system performance)
- **Timeout**: 60 seconds per image (prevents hanging on problematic images)
- **Memory**: Low memory footprint (processes one image at a time)

## Requirements

### Prerequisites
- **OFIQ C++ library**: Must be built and installed (see `OFIQ-Project/scripts/build.cmd`)
- **OFIQ executable**: `OFIQSampleApp.exe` must be available at the specified path
- **Config file**: `ofiq_config.jaxn` must be available at the specified path

### Python Dependencies
- `pathlib` (standard library)
- `argparse` (standard library)
- `csv` (standard library)
- `re` (standard library)
- `subprocess` (standard library)

No external Python packages are required - the script uses only standard library modules.

## Troubleshooting

### "OFIQ executable not found"
- Ensure `OFIQSampleApp.exe` exists at the default path or specify `--ofiq_exe`
- Verify that OFIQ was built successfully (see `evaluations/OFIQ/OFIQ-Project/scripts/build.cmd`)

### "Config file not found"
- Ensure `ofiq_config.jaxn` exists at the default path or specify `--config`
- Check that the OFIQ project data directory is present at `evaluations/OFIQ/OFIQ-Project/data/`

### "No images found"
- Verify the `--input_dir` path is correct
- Check that images have the expected extensions (default: `.png`, `.jpg`, `.jpeg`, `.webp`)
- Use `--extensions` to specify different file types

### Timeout errors
- Large images may take longer to process
- Consider resizing images before evaluation if timeouts are frequent
- The 60-second timeout can be adjusted in the code if needed

### Low UQS scores
- UQS scores below 50 may indicate poor image quality
- Common issues: blur, poor lighting, face not detected, extreme angles
- Review the images with low scores to identify patterns

## Integration with Other Evaluations

The OFIQ results can be combined with FairFace predictions by matching on `case_id`:

```python
import pandas as pd

# Load OFIQ results
ofiq_df = pd.read_csv("evaluations/OFIQ/ofiq_results.csv")

# Load FairFace predictions
fairface_df = pd.read_csv("evaluations/fairface/outputs/gpt-image-1/fairface_predictions.csv")

# Merge on case_id
combined = pd.merge(fairface_df, ofiq_df, on="case_id", how="left")

# Analyze: quality vs. prediction accuracy
combined.groupby("pred_race")["uqs"].mean()
```
