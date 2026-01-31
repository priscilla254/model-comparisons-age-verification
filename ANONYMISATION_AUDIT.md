# Anonymisation Audit for Publication

Areas in the project that may need anonymisation before publishing on GitHub or in a paper.

---

## 1. Already anonymised

| Item | Status |
|------|--------|
| **research_outputs/generations.jsonl** | `image_path` converted from absolute (`C:\Users\prisc\...`) to relative (`research_outputs/...`). Run `python scripts/anonymise_generations_paths.py` if you add new entries. |

---

## 2. Jupyter notebook outputs (high priority)

Notebooks store cell outputs in the `.ipynb` JSON. These often include full paths from `print()`, warnings, and tracebacks.

**Files affected:**
- `evaluations/plot.ipynb`
- `evaluations/OFIQ/ofiq_cross_model_analysis.ipynb`
- `evaluations/CosineSimilarity/cosine_cross_model_analysis.ipynb`
- `evaluations/fairface/fairface_cross_model_analysis.ipynb`
- `evaluations/fairface/outputs/gpt-image-1/fairface_analysis_gpt.ipynb`
- `evaluations/fairface/outputs/midjourney/fairface_analysis.ipynb`
- `evaluations/fairface/outputs/midjourney/analysis_outputs/fairface_analysis_midjourney.ipynb`
- `evaluations/fairface/outputs/sdxl-web/analysis_outputs/fairface_analysis_sdxl.ipynb`
- `evaluations/OFIQ/outputs/gpt-image-1/ofiq_analysis.ipynb`
- `evaluations/OFIQ/outputs/midjourney/ofiq_analysis.ipynb`
- `evaluations/OFIQ/outputs/sdxl-web/ofiq_analysis.ipynb`

**Examples of exposed paths:**
- `C:\Users\prisc\AppData\Local\Temp\ipykernel_...`
- `c:\Users\prisc\OneDrive - University of Kent\model_comparisons_age_verification\...`
- `c:\Users\prisc\OneDrive - University of Kent\model_comparisons_age_verification\.venv\Lib\site-packages\...`

**Action:** Clear notebook outputs before committing:
```powershell
jupyter nbconvert --clear-output --inplace evaluations/plot.ipynb
# Repeat for each notebook, or use a loop
```

Or in Jupyter: `Cell → All Output → Clear`.

---

## 3. CSV files (low risk)

Evaluation CSVs (FairFace, OFIQ, CosineSimilarity) use **relative paths** only:
- `research_outputs\gpt-image-1\...`
- `evaluations\fairface\outputs\...`

No username or machine-specific paths. No change needed.

---

## 4. IWBF26 paper

| Item | Status |
|------|--------|
| **iwbf26.tex** | Uses `\author{Author}` placeholder for double-blind review. Replace with real author details when submitting the camera-ready version. |

---

## 5. Gitignored (not on GitHub)

These contain full paths but are ignored and will not be pushed:

- `research_outputs/` (including `generations.jsonl`)
- `evaluations/OFIQ/OFIQ-Project/build/`
- `evaluations/OFIQ/OFIQ-Project/install_x86_64/`
- `.env` (API keys, Discord tokens)

---

## 6. Config and secrets

| Item | Status |
|------|--------|
| **config.py** | Uses `os.getenv()`; no hardcoded paths or secrets. |
| **.env** | Gitignored; contains Discord/API keys. Ensure it is never committed. |

---

## Recommended pre-publication checklist

1. Run `python scripts/anonymise_generations_paths.py` if `generations.jsonl` has new entries.
2. Clear outputs from all Jupyter notebooks (see Section 2).
3. Search for `prisc`, `Users\`, `OneDrive`, `University of Kent` in tracked files.
4. Update `\author{Author}` in the paper when moving from review to camera-ready.
5. Confirm `.env` is in `.gitignore` and not staged.
