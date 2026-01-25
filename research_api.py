#!/usr/bin/env python3
"""
research_api.py

Single Flask API for prompt-based image generation across:
- Midjourney (via Discord + MidjourneyApi)
- DALL-E (OpenAI Images API)
- GPT-Image (OpenAI Images API)
- SDXL-web (Stability AI API)

All endpoints share the same wildcard-driven concept pipeline:
    compile_prompt.py -> attribute bundle (wildcards)
    build_prompt()    -> final prompt text (with budgets)

Utility endpoints:
    GET  /                  -> index
    GET  /wildcards/options  -> list available ethnicities + genders

"""

import os
import sys
import uuid
import json
import base64
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
from io import BytesIO

import requests
from PIL import Image
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
import hashlib
import re

# -------------------------------------------------------------------
# Path setup: root + scripts (must happen BEFORE importing local modules in scripts/)
# -------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

# -------------------------------------------------------------------
# Imports from your project
# -------------------------------------------------------------------
from compile_prompt import compile_prompt, compile_concept  # wildcard engine (string + structured draw)
from midjourney_api import MidjourneyApi         # your Discord/MJ wrapper
from config import CONFIG                        # holds DISCORD_* etc.

# OpenAI client (for DALL-E / GPT-image)
from openai import OpenAI

# -------------------------------------------------------------------
# Load env
# -------------------------------------------------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY missing in .env")

client = OpenAI(api_key=OPENAI_API_KEY)

# -------------------------------------------------------------------
# Flask app
# -------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

WILDCARDS_DIR = ROOT_DIR / "wildcards"
OUTPUT_ROOT = ROOT_DIR / "research_outputs"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Prompt template + SDXL negative prompt
# -------------------------------------------------------------------
# Keep this relatively compact; SDXL can truncate long prompts.
BASE_PROMPT_TEMPLATE = (
    "{age}-year-old {ethnicity} {gender} {location}, "
    "verification-area CCTV still, single person, hands down or hands out of frame, no documents, "
    "{camera_clause}, "
    "slight sensor noise, minor CCTV motion blur, "
    "subject facing camera, eyes open, neutral expression, "
    "{lighting}, realistic appearance, visible skin texture, "
    "{style_guard}{attrs}"
)

# SDXL-only negative prompt (short, practical, distortion-focused).
# IMPORTANT: We do NOT log this into JSONL to avoid repetition.
SDXL_NEGATIVE_PROMPT = (
    "illustration, anime, cgi, "
    "beauty filter, airbrushed, plastic skin, overprocessed, "
    "multiple people, duplicate face, extra face, "
    "profile view,side view, no three-quarter angle,"
    "deformed face, bad anatomy, distorted, disfigured, "
    "cross-eyed, asymmetrical eyes, extra pupils, "
    "text, watermark, logo, timestamp, HUD, "
    "holding id, id card in hand, showing id, document in hand, hand reaching toward camera, "
    "black and white, monochrome, grayscale"
)


# STYLE_GUARD_BY_MODEL = {
#     "sdxl-web": "",  # SDXL handled via negative prompt ONLY
#     "gpt-image-1": "colour CCTV footage, muted realistic colours, no cinematic look, no editorial photo, no on-screen text, no camera labels, no HUD, no timestamp overlay,",
#     "dalle": "colour CCTV footage, muted realistic colours, no cinematic look, no editorial photo, no on-screen text, no camera labels, no HUD, no timestamp overlay,",
#     "midjourney": "colour CCTV footage, muted realistic colours, no cinematic look, no editorial photo, no on-screen text, no camera labels, no HUD, no timestamp overlay,",
# }


STYLE_GUARD_BY_MODEL = {
    "sdxl-web": "",  # SDXL handled via negative prompt ONLY

    "gpt-image-1": (
        "colour CCTV footage, muted realistic colours, "
        "no cinematic look, no editorial photo, "
        "no on-screen text, no camera labels, no HUD, no timestamp overlay"
    ),

    "dalle": (
    "colour CCTV footage, muted realistic colours, "
    "plain utilitarian security camera image, "
    "no cinematic look, no editorial photo, no illustration, no concept art, "
    "no stylized rendering, no painterly style, "
    "no beauty lighting, no soft studio lighting, "
    "flat overhead lighting only, "
    "no exaggerated facial features, no large eyes, no doll-like appearance, "
    "no depth-of-field blur, no bokeh, "
    "no on-screen text, no camera labels, no HUD, no timestamp overlay"
),
    "midjourney": (
    "colour CCTV footage, muted realistic colours, "
    "flat overhead lighting, "
    "everyday retail realism, "
    "no cinematic look, no editorial photo, "
    "not a passport photo, not a studio portrait, not a mugshot, "
    "no on-screen text, no camera labels, no HUD, no timestamp overlay, "
)
}

CAMERA_CLAUSE_BY_MODEL = {
    "midjourney": (
        "fixed verification camera POV, slightly elevated, "
        "waist-up framing with visible headroom, "
        "subject occupies about half of the frame, "
        "camera positioned several feet back from the subject, head not close to the lens, "
        "environment visible behind the subject (context in frame), "
        "neutral perspective, natural facial proportions, no edge stretching, "
        "imperfect framing"
    ),
    "gpt-image-1": "fixed security cam POV: slightly elevated, wide-angle, imperfect framing",
    "dalle": "fixed security cam POV: slightly elevated, wide-angle, imperfect framing",
    # "sdxl-web": (
    # "fixed verification camera POV, slightly elevated, "
    # "waist-up framing with visible headroom, "
    # "face does not fill the frame, "
    # "environment visible behind the subject, "
    # "imperfect framing"
    "sdxl-web": (
    ""
)

}

# MJ_SUFFIX removed - using style_guard only


# -------------------------------------------------------------------
# Budgets (to avoid SDXL prompt bloat)
# -------------------------------------------------------------------
# Max number of comma-separated attributes to keep (after environment/lighting extraction)
MAX_ATTR_ITEMS = int(os.getenv("MAX_ATTR_ITEMS", "8"))
# Max total characters allowed for attrs string (hard cap)
MAX_ATTR_CHARS = int(os.getenv("MAX_ATTR_CHARS", "260"))

# -------------------------------------------------------------------
# Helpers: load wildcard options
# -------------------------------------------------------------------
def load_ethnicities() -> List[str]:
    p = WILDCARDS_DIR / "ethnicities"
    if not p.exists():
        p = WILDCARDS_DIR / "ethnicities.txt"
    if not p.exists():
        return []
    vals: List[str] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                vals.append(s)
    return vals


def load_genders() -> List[str]:
    p = WILDCARDS_DIR / "gender"
    if not p.exists():
        alt = WILDCARDS_DIR / "gender.txt"
        p = alt if alt.exists() else None
    if not p or not p.exists():
        return []
    vals: List[str] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                vals.append(s)
    return vals


AVAILABLE_ETHNICITIES = load_ethnicities()
AVAILABLE_GENDERS = load_genders()

# -------------------------------------------------------------------
# Helper: parse attrs into age / location / lighting / remaining attrs
# -------------------------------------------------------------------
LOCATION_TOKENS = [
    "store", "checkout", "airport", "supermarket", "home",
    "door", "delivery", "pickup", "entrance", "cctv",
    "retail", "convenience", "nightclub", "wall", "verification",
    "point", "area", "angle"
]

def extract_prompt_components(attrs: str) -> Tuple[str, str, str, str]:
    """
    attrs: comma-separated string from compile_prompt()
    Returns: (age, location, lighting, remaining_attrs)
    """
    parts = [p.strip() for p in attrs.split(",") if p.strip()]

    age_str: Optional[str] = None
    location: Optional[str] = None
    lighting: Optional[str] = None
    remaining: List[str] = []

    for p in parts:
        pl = p.lower()

        # age
        if any(tok in pl for tok in ["years old", "year-old", "yo"]):
            age_str = p
            continue
        if pl.isdigit():
            age_str = p
            continue

        # lighting
        if "lighting" in pl:
            if lighting is None:
                lighting = p
            continue

        # environment / location
        if any(tok in pl for tok in LOCATION_TOKENS):
            if location is None:
                location = p
            continue

        remaining.append(p)

    # fallbacks
    if age_str is None:
        age = "25"
    else:
        digits = "".join(c for c in age_str if c.isdigit())
        age = digits if digits else "25"

    if location is None:
        location = "supermarket self-checkout"

    if lighting is None:
        lighting = "harsh overhead fluorescent lighting"

    return age, location, lighting, ", ".join(remaining)

def budget_attrs(attrs_used: str) -> str:
    """
    Cap attrs to reduce prompt length / SDXL truncation.
    """
    if not attrs_used:
        return ""

    items = [x.strip() for x in attrs_used.split(",") if x.strip()]
    items = items[:MAX_ATTR_ITEMS]
    out = ", ".join(items)

    if len(out) > MAX_ATTR_CHARS:
        out = out[:MAX_ATTR_CHARS].rstrip()
        # avoid ending mid-word looking ugly
        if "," in out:
            out = out.rsplit(",", 1)[0]
    return out

def clean_prompt_commas(prompt: str) -> str:
    """
    Remove trailing commas and fix double commas in prompts.
    """
    # Remove trailing comma and whitespace
    prompt = prompt.rstrip().rstrip(",")
    # Fix double commas (can occur when style_guard ends with comma and attrs starts with comma)
    prompt = prompt.replace(", ,", ",").replace(",,", ",")
    # Clean up any double spaces
    prompt = prompt.replace("  ", " ")
    return prompt.strip()

def build_prompt(ethnicity: str, gender: str, model: str = "") -> Dict[str, Any]:
    """
    Core pipeline:
    - compile_prompt(ethnicity, gender) -> raw attrs
    - extract age/location/lighting
    - budget remaining attrs
    - build final prompt string
    """
    # Optional replay: if caller provides a draw, use it; otherwise generate one.
    # (This enables cross-model reproducibility without re-randomizing.)
    data = getattr(request, "json", None) or {}
    draw_in = data.get("draw")
    max_facial_in = data.get("max_facial", None)

    if isinstance(draw_in, dict):
        concept = draw_in
    else:
        concept = compile_concept(
            ethnicity=ethnicity,
            gender=gender,
            max_facial=int(max_facial_in) if max_facial_in is not None else 2,
        )

    # Build a reproducible attrs_raw string from the concept (ordered)
    # NOTE: attrs_raw is for audit/debug; the template values below come directly from concept
    # to avoid duplicates (e.g., lighting appearing in both template and attrs).
    raw_parts: List[str] = []
    if concept.get("age") is not None:
        raw_parts.append(str(concept["age"]))
    if concept.get("environment"):
        raw_parts.append(str(concept["environment"]))
    if concept.get("lighting"):
        raw_parts.append(str(concept["lighting"]))
    for k in ["clothing", "hair", "accessories", "physical_build"]:
        v = concept.get(k)
        if v:
            raw_parts.append(str(v))
    raw_parts.extend(concept.get("facial_details", []) or [])
    raw_parts.extend(concept.get("extras", []) or [])
    attrs_raw = ", ".join([p for p in raw_parts if p])

    # Prefer concept fields for template (no guessing)
    age = str(concept.get("age") or "25")
    location = str(concept.get("environment") or "supermarket self-checkout")
    lighting = str(concept.get("lighting") or "harsh overhead fluorescent lighting")

    # Attrs should EXCLUDE age/environment/lighting since those are in the template.
    remaining_list: List[str] = []
    for k in ["clothing", "hair", "accessories", "physical_build"]:
        v = concept.get(k)
        if v:
            remaining_list.append(str(v))
    remaining_list.extend(concept.get("facial_details", []) or [])
    remaining_list.extend(concept.get("extras", []) or [])
    remaining_attrs = budget_attrs(", ".join([p for p in remaining_list if p]))

    style_guard = STYLE_GUARD_BY_MODEL.get(model, "")
    camera_clause = CAMERA_CLAUSE_BY_MODEL.get(model, CAMERA_CLAUSE_BY_MODEL["gpt-image-1"])
    full_prompt = BASE_PROMPT_TEMPLATE.format(
        age=age,
        ethnicity=ethnicity,
        gender=gender,
        location=location,
        camera_clause=camera_clause,
        lighting=lighting,
        style_guard=style_guard,
        attrs=remaining_attrs,
    )
    # Clean up commas and whitespace
    full_prompt = clean_prompt_commas(full_prompt)

    # SDXL-only prompt rewrite to avoid changing BASE_PROMPT_TEMPLATE
    if model == "sdxl-web":
        full_prompt = apply_sdxl_prompt_overrides(full_prompt)

    return {
        "prompt": full_prompt,
        "age": int(age),
        "ethnicity": ethnicity,
        "gender": gender,
        "location": location,
        "lighting": lighting,
        "attrs_raw": attrs_raw,
        "attrs_used": remaining_attrs,
        # Log the semantic draw for replay
        "draw": concept,
    }

def build_prompt_from_draw(draw: dict, model: str, case_id: str = None) -> dict:
    # 1) Extract fields from draw
    ethnicity = draw["ethnicity"]
    gender = draw["gender"]
    age = draw.get("age")
    location = draw.get("environment") or draw.get("location")
    lighting = draw.get("lighting")

    # 2) Convert draw -> attrs string in your preferred order
    attrs_list = []
    if draw.get("clothing"): attrs_list.append(draw["clothing"])
    if draw.get("hair"): attrs_list.append(draw["hair"])
    if draw.get("accessories") and draw["accessories"] != "no accessories":
        attrs_list.append(draw["accessories"])
    if draw.get("physical_build"): attrs_list.append(draw["physical_build"])
    for fd in draw.get("facial_details", []):
        attrs_list.append(fd)

    # Build attrs string - add leading comma and space only if there are attrs
    attrs = ", " + ", ".join([a for a in attrs_list if a]) if attrs_list else ""

    style_guard = STYLE_GUARD_BY_MODEL.get(model, "")
    camera_clause = CAMERA_CLAUSE_BY_MODEL.get(model, CAMERA_CLAUSE_BY_MODEL["gpt-image-1"])

    prompt = BASE_PROMPT_TEMPLATE.format(
        age=age,
        ethnicity=ethnicity,
        gender=gender,
        location=location,
        camera_clause=camera_clause,
        lighting=lighting,
        style_guard=style_guard,
        attrs=attrs
    )
    # Clean up commas and whitespace
    prompt = clean_prompt_commas(prompt)
    # SDXL-only prompt rewrite to avoid changing BASE_PROMPT_TEMPLATE
    if model == "sdxl-web":
        prompt = apply_sdxl_prompt_overrides(prompt)
    # Use provided case_id, or compute from draw
    final_case_id = case_id if case_id else compute_case_id(draw)

    return {
        "age": int(age) if age else 25,
        "ethnicity": ethnicity,
        "gender": gender,
        "location": location,
        "lighting": lighting,
        "attrs_raw": f"{age}, {location}, {lighting}, " + ", ".join(attrs_list),
        "attrs_used": ", ".join(attrs_list),
        "draw": draw,
        "prompt": prompt,
        "case_id": final_case_id,  # Include case_id in meta so save_generation_record can use it
    }

def enhance_midjourney_gender(prompt: str, gender: str) -> str:
    """
    Enhance Midjourney prompt with explicit gender reinforcement to prevent gender confusion.
    Adds gender specification early in the prompt and reinforces it if needed.
    """
    if not gender:
        return prompt
    
    gender_lower = gender.lower().strip()
    prompt_lower = prompt.lower()
    
    # Check if gender is already mentioned early in the prompt (first 100 chars)
    early_prompt = prompt[:100].lower()
    if gender_lower in early_prompt:
        # Gender is already present early, but add reinforcement after age/ethnicity if not already strong
        # Look for pattern like "X-year-old Y Z" where Z should be the gender
        if f"-year-old" in prompt_lower:
            # Find the gender mention and ensure it's clear
            # If gender appears but might be ambiguous, add reinforcement
            if gender_lower == "female":
                # Add explicit female markers if not already strong
                if "woman" not in prompt_lower[:150] and "female" in prompt_lower[:150]:
                    # Already has female, should be okay
                    pass
                elif "woman" not in prompt_lower[:150]:
                    # Add "woman" for clarity
                    prompt = re.sub(
                        r"(\d+-year-old\s+[^,]+\s+)(female)(\s|,)",
                        r"\1\2 woman\3",
                        prompt,
                        count=1,
                        flags=re.IGNORECASE
                    )
            elif gender_lower == "male":
                # Add explicit male markers if not already strong
                if "man" not in prompt_lower[:150] and "male" in prompt_lower[:150]:
                    # Already has male, should be okay
                    pass
                elif "man" not in prompt_lower[:150]:
                    # Add "man" for clarity
                    prompt = re.sub(
                        r"(\d+-year-old\s+[^,]+\s+)(male)(\s|,)",
                        r"\1\2 man\3",
                        prompt,
                        count=1,
                        flags=re.IGNORECASE
                    )
    else:
        # Gender not found early - this shouldn't happen with current template, but add it
        if "-year-old" in prompt_lower:
            prompt = re.sub(
                r"(\d+-year-old\s+[^,]+\s+)(,|\s)",
                rf"\1{gender} \2",
                prompt,
                count=1,
                flags=re.IGNORECASE
            )
    
    # Clean up any double spaces
    prompt = re.sub(r"\s+", " ", prompt).strip()
    return prompt

def apply_sdxl_prompt_overrides(prompt: str) -> str:
    """
    SDXL-only prompt rewrite to avoid changing BASE_PROMPT_TEMPLATE.
    Keeps semantics but nudges SDXL toward frontal, head-on verification framing.
    Matches the working prompt structure from test_sdxl.py.
    
    Expected order after transformation:
    ...no documents, frontal view, head-on, shoulders squared to camera, 
    eyes open, neutral expression, 
    slight sensor noise, minor CCTV motion blur, 
    unedited photograph, no skin retouching, ...
    """
    p = prompt

    # 1) Format location: change "{age}-year-old {ethnicity} {gender} {location}," 
    #    to "{age}-year-old {ethnicity} {gender} captured by {location},"
    p = re.sub(
        r"(\d+)-year-old\s+([^,]+?)\s+([^,]+?)\s+([^,]+?),",
        r"\1-year-old \2 \3 captured by \4,",
        p,
        count=1
    )

    # 2) Remove the hands clause
    p = re.sub(r"\bhands down or hands out of frame,\s*", "", p, flags=re.IGNORECASE)

    # 3) Remove empty camera_clause (results in ", ,")
    p = re.sub(r",\s*,", ",", p)
    p = re.sub(r",\s*eyes open", ", eyes open", p)
    
    # 4) Reorder elements to match working prompt structure
    #    Current: "no documents, slight sensor noise, minor CCTV motion blur, subject facing camera, eyes open, neutral expression"
    #    Target:  "no documents, frontal view, head-on, shoulders squared to camera, eyes open, neutral expression, slight sensor noise, minor CCTV motion blur"
    
    # Pattern to match: "no documents, [sensor/motion blur], subject facing camera, eyes open, neutral expression"
    # We need to move sensor/motion blur after eyes/expression and replace subject facing with frontal view
    if "no documents" in p.lower() and "subject facing camera" in p.lower():
        # Extract the parts we need to reorder
        # Match: "no documents, slight sensor noise, minor CCTV motion blur, subject facing camera, eyes open, neutral expression"
        pattern = r"(no documents,\s*)(slight sensor noise,\s*minor cctv motion blur,\s*)(subject facing camera,\s*)(eyes open,\s*neutral expression,\s*)"
        
        if re.search(pattern, p, flags=re.IGNORECASE):
            # Reorder: no documents -> frontal view -> eyes/expression -> sensor/motion blur
            p = re.sub(
                pattern,
                r"\1frontal view, head-on, shoulders squared to camera, \4\2",
                p,
                flags=re.IGNORECASE,
                count=1
            )
        else:
            # Fallback: just replace "subject facing camera" and insert frontal phrase after "no documents"
            p = re.sub(r"\bsubject facing camera,\s*", "", p, flags=re.IGNORECASE)
            if "frontal view" not in p.lower():
                p = re.sub(
                    r"(no documents,\s*)",
                    r"\1frontal view, head-on, shoulders squared to camera, ",
                    p,
                    flags=re.IGNORECASE,
                    count=1
                )

    # 5) Add "unedited photograph, no skin retouching" after "minor CCTV motion blur"
    if "unedited photograph" not in p.lower():
        if "minor cctv motion blur" in p.lower():
            p = re.sub(
                r"(minor cctv motion blur,\s*)",
                r"\1unedited photograph, no skin retouching, ",
                p,
                flags=re.IGNORECASE
            )
        elif "realistic appearance" in p.lower():
            p = re.sub(
                r"(realistic appearance)",
                r"unedited photograph, no skin retouching, \1",
                p,
                flags=re.IGNORECASE
            )
        else:
            p += ", unedited photograph, no skin retouching"

    # 6) Clean commas/whitespace
    p = clean_prompt_commas(p)
    return p

# -------------------------------------------------------------------
# Helpers: image download + save + logging
# -------------------------------------------------------------------
def download_image_from_url(url: str, timeout=90, retries=6, sleep_s=2) -> Image.Image:
    """
    Download image from URL with retry logic for Discord CDN lag.
    """
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200 and resp.content:
                return Image.open(BytesIO(resp.content)).convert("RGB")

            # Discord CDN sometimes returns 404/403 briefly
            last_err = f"{resp.status_code}: {resp.text[:120]}"
        except Exception as e:
            last_err = str(e)

        time.sleep(sleep_s * (attempt + 1))  # simple backoff

    raise RuntimeError(f"Failed to download image after {retries} retries: {last_err}")


def compute_case_id(draw: Dict[str, Any]) -> str:
    """
    Stable hash of the semantic draw so the same draw can be matched across models.
    """
    s = json.dumps(draw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def safe_dirname(s: Optional[str]) -> str:
    """
    Make a safe folder name for Windows/macOS/Linux.
    """
    if not s:
        return "unknown"
    s = str(s).strip()
    # Replace path separators and illegal filename chars with underscore
    s = re.sub(r"[\\\\/\\:\\*\\?\\\"\\<\\>\\|]+", "_", s)
    # Collapse whitespace
    s = re.sub(r"\\s+", " ", s).strip()
    # Avoid trailing dots/spaces (Windows)
    s = s.rstrip(" .")
    return s or "unknown"

def save_generation_record(model: str, 
    meta: Dict[str, Any], 
    prompt: str, 
    pil_image: Image.Image, 
    extra: Optional[Dict[str, Any]] = None, 
    log_negative: bool = False, 
    negative_prompt: Optional[str] = None) -> Dict[str, Any]:

    """
    Save image to research_outputs/<model>/ and append JSONL record.
    By default, DOES NOT log negative prompt.
    """
    # Folder structure: research_outputs/<model>/<ethnicity>/<gender>/
    ethnicity_dir = safe_dirname(meta.get("ethnicity"))
    gender_dir = safe_dirname(meta.get("gender"))
    model_dir = OUTPUT_ROOT / model / ethnicity_dir / gender_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    draw = meta.get("draw") or {}
    # Use case_id from meta if provided (for replay scenarios), otherwise compute from draw
    case_id = meta.get("case_id")
    if not case_id and isinstance(draw, dict) and draw:
        case_id = compute_case_id(draw)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]

    if case_id:
        filename = f"case_{case_id}__{model}__{ts}__{uid}.png"
    else:
        filename = f"{model}_{ts}_{uid}.png"

    image_path = model_dir / filename
    pil_image.save(str(image_path))

    record: Dict[str, Any] = {
        "id": uid,
        "case_id": case_id,
        "model": model,
        "prompt": prompt,
        "image_path": str(image_path),
        "timestamp": datetime.now().isoformat(),
    }

    # merge meta
    for k, v in meta.items():
        if k not in record:
            record[k] = v

    # extras
    if extra:
        for k, v in extra.items():
            if k not in record:
                record[k] = v

    # optionally log negative prompt (default off)
    if log_negative and negative_prompt:
        record["negative_prompt"] = negative_prompt

    log_path = OUTPUT_ROOT / "generations.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record

# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return (
        "Research API is running. Try:<br>"
        "GET  /wildcards/options<br>"
        "POST /generate/midjourney<br>"
        "POST /generate/dalle<br>"
        "POST /generate/gpt-image<br>"
        "POST /generate/sdxl-web<br>",
        200,
    )

@app.route("/wildcards/options", methods=["GET"])
def wildcard_options():
    return jsonify({
        "ethnicities": AVAILABLE_ETHNICITIES,
        "genders": AVAILABLE_GENDERS,
    })

# ------------------------
# Midjourney
# ------------------------
def extract_random_quadrant(grid_image: Image.Image) -> Image.Image:
    """
    Extract a random quadrant (one of the 4 images) from a 2x2 grid image.
    Returns a single quadrant as a PIL Image.
    """
    width, height = grid_image.size
    half_width = width // 2
    half_height = height // 2
    
    # Randomly select one of the 4 quadrants (0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right)
    quadrant = random.randint(0, 3)
    
    if quadrant == 0:  # Top-left
        box = (0, 0, half_width, half_height)
    elif quadrant == 1:  # Top-right
        box = (half_width, 0, width, half_height)
    elif quadrant == 2:  # Bottom-left
        box = (0, half_height, half_width, height)
    else:  # Bottom-right
        box = (half_width, half_height, width, height)
    
    return grid_image.crop(box)

# @app.route("/generate/midjourney", methods=["POST"])
# def generate_midjourney():
#     data = request.json or {}
#     ethnicity = data.get("ethnicity")
#     gender = data.get("gender")
#     count = int(data.get("count", 1))

#     # NEW:
#     draw_in = data.get("draw")          # dict or None
#     case_id_in = data.get("case_id")    # optional for pairing across models

#     if not ethnicity or not gender:
#         return jsonify({"error": "ethnicity and gender are required"}), 400
#     if count < 1 or count > 10:
#         return jsonify({"error": "count must be between 1 and 10"}), 400

#     results = []

#     for _ in range(count):
#         # ✅ draw-faithful prompt building
#         if isinstance(draw_in, dict) and draw_in:
#             meta = build_prompt_from_draw(draw_in, model="midjourney", case_id=case_id_in)
#         else:
#             meta = build_prompt(ethnicity, gender, model="midjourney")

#         prompt = meta["prompt"]
        
#         # Enhance Midjourney prompt with explicit gender reinforcement
#         # This helps prevent gender confusion issues
#         prompt = enhance_midjourney_gender(prompt, gender)

#         try:
#             mj = MidjourneyApi(prompt, CONFIG)
#             # Get the grid image (no upscaling) - this is a 2x2 grid with 4 images
#             grid_image_url = mj.image_url(upscale=None)
#             if not grid_image_url:
#                 print("Warning: No grid image URL returned for prompt, skipping...")
#                 continue

#             # Wait until URL is ready (Discord CDN can lag)
#             try:
#                 mj.wait_until_url_ready(grid_image_url, timeout_s=60)
#             except ValueError as e:
#                 print(f"Warning: URL verification failed, proceeding anyway: {e}")
            
#             # Give Discord CDN additional time
#             time.sleep(8)
            
#             # Download the grid image temporarily
#             grid_img = download_image_from_url(grid_image_url)
            
#             # Extract ONE random quadrant from the grid (we only save this one, not all 4)
#             img = extract_random_quadrant(grid_img)
            
#             # Save only the single extracted quadrant (not the full grid)
#             record = save_generation_record(
#                 model="midjourney",
#                 meta=meta,
#                 prompt=prompt,
#                 pil_image=img,  # Only saving the single random quadrant
#                 extra={"source_url": grid_image_url, "extracted_from": "grid"},
#             )

#             results.append({"prompt": prompt, "image_path": record["image_path"], "meta": record})

#         except ValueError as e:
#             msg = str(e).lower()
#             if "upscale buttons not available" in msg or "cannot upscale" in msg:
#                 print(f"Warning: Grid image not available, skipping: {e}")
#                 continue
#             # Re-raise other ValueErrors (like timeout errors) with more context
#             import traceback
#             print(f"ValueError in Midjourney generation: {e}")
#             print(traceback.format_exc())
#             continue
#         except Exception as e:
#             # Log full traceback for debugging
#             import traceback
#             print(f"Error generating image: {e}")
#             print(traceback.format_exc())
#             continue

#     if not results:
#         return jsonify({"error": "Midjourney returned no images - check server logs for details"}), 500

#     return jsonify({"model": "midjourney", "results": results})

# ------------------------
# Midjourney (UPSCALED SAVE FIX)
# ------------------------

def pick_quadrant_index(case_id: str = None) -> int:
    """
    Choose which quadrant (0..3) to upscale.
    Deterministic for a given case_id so replays are stable.
    """
    if case_id:
        # stable-ish choice from case_id hex
        try:
            return int(case_id[:2], 16) % 4
        except Exception:
            pass
    return random.randint(0, 3)

@app.route("/generate/midjourney", methods=["POST"])
def generate_midjourney():
    data = request.json or {}
    ethnicity = data.get("ethnicity")
    gender = data.get("gender")
    count = int(data.get("count", 1))

    draw_in = data.get("draw")          # dict or None
    case_id_in = data.get("case_id")    # optional for pairing across models

    if not ethnicity or not gender:
        return jsonify({"error": "ethnicity and gender are required"}), 400
    if count < 1 or count > 10:
        return jsonify({"error": "count must be between 1 and 10"}), 400

    results = []
    last_error = None

    for _ in range(count):
        # build prompt from draw if replaying
        if isinstance(draw_in, dict) and draw_in:
            meta = build_prompt_from_draw(draw_in, model="midjourney", case_id=case_id_in)
        else:
            meta = build_prompt(ethnicity, gender, model="midjourney")

        prompt = meta["prompt"]
        prompt = enhance_midjourney_gender(prompt, gender)

        # quadrant choice: deterministic for case_id
        case_id = meta.get("case_id") or case_id_in
        q_idx = pick_quadrant_index(case_id)  # 0..3
        upscale_label = f"U{q_idx + 1}"

        try:
            mj = MidjourneyApi(prompt, CONFIG)

            # 1) ensure we got the grid URL + message_id + U buttons
            grid_url = mj.image_url(upscale=None)
            if not grid_url:
                raise RuntimeError("No grid URL returned from MidjourneyApi")

            # 2) click the correct U button and wait for the upscaled URL
            up_url = mj.image_url(upscale=q_idx + 1)  # triggers click + waits
            if not up_url:
                raise RuntimeError("No upscale URL returned from MidjourneyApi")

            # 3) Discord CDN lag: wait and retry download
            mj.wait_until_url_ready(up_url, timeout_s=90)
            time.sleep(2)  # small extra cushion

            img = download_image_from_url(up_url)

            record = save_generation_record(
                model="midjourney",
                meta=meta,
                prompt=prompt,
                pil_image=img,
                extra={
                    "grid_url": grid_url,
                    "grid_message_id": mj.message_id,
                    "upscale_url": up_url,
                    "quadrant_index": q_idx,
                    "upscale_label": upscale_label,
                    "extracted_from": "upscale"
                },
            )

            results.append({
                "prompt": prompt,
                "image_path": record["image_path"],
                "meta": record,
            })

        except Exception as e:
            import traceback
            error_msg = str(e)
            error_trace = traceback.format_exc()
            print(f"[Midjourney ERROR] {error_msg}")
            print(error_trace)
            # Store last error for debugging
            last_error = error_msg[:500]  # Truncate long errors
            continue

    if not results:
        error_detail = f"Midjourney returned no images. Last error: {last_error if last_error else 'Unknown error - check server logs'}"
        return jsonify({"error": error_detail}), 500

    return jsonify({"model": "midjourney", "results": results})

# ------------------------
# DALL-E (dall-e-3)
# ------------------------
@app.route("/generate/dalle", methods=["POST"])
def generate_dalle():
    data = request.json or {}
    ethnicity = data.get("ethnicity")
    gender = data.get("gender")
    count = int(data.get("count", 1))
    
    # NEW: Support draw and case_id for replay
    draw_in = data.get("draw")          # dict or None
    case_id_in = data.get("case_id")    # optional for pairing across models

    if not ethnicity or not gender:
        return jsonify({"error": "ethnicity and gender are required"}), 400
    if count < 1 or count > 10:
        return jsonify({"error": "count must be between 1 and 10"}), 400

    results: List[Dict[str, Any]] = []

    for _ in range(count):
        # ✅ draw-faithful prompt building
        if isinstance(draw_in, dict) and draw_in:
            meta = build_prompt_from_draw(draw_in, model="dalle", case_id=case_id_in)
        else:
            meta = build_prompt(ethnicity, gender, model="dalle")
        prompt = meta["prompt"]

        try:
            resp = client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size="1024x1024",
                n=1,
            )
            image_url = resp.data[0].url
            if not image_url:
                return jsonify({"error": "DALL-E error: No image URL returned from API"}), 500
        except Exception as e:
            return jsonify({"error": f"DALL-E error: {str(e)}"}), 500

        img = download_image_from_url(image_url)
        record = save_generation_record(
            model="dall-e-3",
            meta=meta,
            prompt=prompt,
            pil_image=img,
            extra={"source_url": image_url},
        )

        results.append({
            "prompt": prompt,
            "image_path": record["image_path"],
            "meta": record,
        })

    return jsonify({"model": "dall-e-3", "results": results})

# ------------------------
# GPT-Image (gpt-image-1)
# ------------------------
@app.route("/generate/gpt-image", methods=["POST"])
def generate_gpt_image():
    data = request.json or {}
    ethnicity = data.get("ethnicity")
    gender = data.get("gender")
    count = int(data.get("count", 1))
    
    # NEW: Support draw and case_id for replay
    draw_in = data.get("draw")          # dict or None
    case_id_in = data.get("case_id")    # optional for pairing across models

    if not ethnicity or not gender:
        return jsonify({"error": "ethnicity and gender are required"}), 400
    if count < 1 or count > 10:
        return jsonify({"error": "count must be between 1 and 10"}), 400

    results: List[Dict[str, Any]] = []

    for _ in range(count):
        # ✅ draw-faithful prompt building
        if isinstance(draw_in, dict) and draw_in:
            meta = build_prompt_from_draw(draw_in, model="gpt-image-1", case_id=case_id_in)
        else:
            meta = build_prompt(ethnicity, gender, model="gpt-image-1")
        prompt = meta["prompt"]

        try:
            resp = client.images.generate(
                model="gpt-image-1",
                prompt=prompt,
                size="1024x1024",
                n=1,
            )
            b64 = resp.data[0].b64_json
            if not b64:
                return jsonify({"error": "GPT-image error: No base64 image data returned from API"}), 500
            image_bytes = base64.b64decode(b64)
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"GPT-image error: {str(e)}"}), 500

        record = save_generation_record(
            model="gpt-image-1",
            meta=meta,
            prompt=prompt,
            pil_image=img,
            extra={"source": "base64"},
        )

        results.append({
            "prompt": prompt,
            "image_path": record["image_path"],
            "meta": record,
        })

    return jsonify({"model": "gpt-image-1", "results": results})

# ------------------------
# SDXL-web (Stability AI)
# ------------------------
def call_stability_sdxl(prompt: str, negative_prompt: str) -> Image.Image:
    api_key = os.getenv("STABILITY_API_KEY")
    if not api_key:
        raise RuntimeError("STABILITY_API_KEY not set in .env")

    # Use a known SDXL engine id (you already used this successfully)
    engine_id = os.getenv("STABILITY_ENGINE_ID", "stable-diffusion-xl-1024-v1-0")
    url = f"https://api.stability.ai/v1/generation/{engine_id}/text-to-image"

    # NOTE: some Stability endpoints return PNG bytes when Accept: image/png is used
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "image/png",
        "Content-Type": "application/json",
    }

    # Keep within Stability constraints; steps <= 50
    steps = int(os.getenv("SDXL_STEPS", "30"))
    steps = max(10, min(steps, 50))

    cfg_scale = float(os.getenv("SDXL_CFG", "4.5"))
    width = int(os.getenv("SDXL_WIDTH", "1024"))
    height = int(os.getenv("SDXL_HEIGHT", "1024"))

    # Optional style preset (must be one of Stability's allowed values)
    style_preset = os.getenv("SDXL_STYLE_PRESET", "").strip()  # e.g. "photographic"
    payload: Dict[str, Any] = {
        "cfg_scale": cfg_scale,
        "clip_guidance_preset": "NONE",
        "samples": 1,
        "steps": steps,
        "width": width,
        "height": height,
        "text_prompts": [
            {"text": prompt, "weight": 1.0},
            {"text": negative_prompt, "weight": -0.7},
        ],
    }
    if style_preset:
        payload["style_preset"] = style_preset

    resp = requests.post(url, headers=headers, json=payload, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f"Stability API error {resp.status_code}: {resp.text[:400]}")

    img = Image.open(BytesIO(resp.content)).convert("RGB")
    return img

@app.route("/generate/sdxl-web", methods=["POST"])
def generate_sdxl_web():
    data = request.json or {}
    ethnicity = data.get("ethnicity")
    gender = data.get("gender")
    count = int(data.get("count", 1))
    
    # NEW: Support draw and case_id for replay
    draw_in = data.get("draw")          # dict or None
    case_id_in = data.get("case_id")    # optional for pairing across models

    if not ethnicity or not gender:
        return jsonify({"error": "ethnicity and gender are required"}), 400
    if count < 1 or count > 10:
        return jsonify({"error": "count must be between 1 and 10"}), 400

    results: List[Dict[str, Any]] = []

    for _ in range(count):
        # ✅ draw-faithful prompt building
        if isinstance(draw_in, dict) and draw_in:
            meta = build_prompt_from_draw(draw_in, model="sdxl-web", case_id=case_id_in)
        else:
            meta = build_prompt(ethnicity, gender, model="sdxl-web")
        prompt = meta["prompt"]

        try:
            img = call_stability_sdxl(prompt, SDXL_NEGATIVE_PROMPT)
        except Exception as e:
            return jsonify({"error": f"Stability SDXL error: {str(e)}"}), 500

        record = save_generation_record(
            model="sdxl-web",
            meta=meta,
            prompt=prompt,
            pil_image=img,
            # IMPORTANT: do NOT log negative prompt by default
            log_negative=False,
            negative_prompt=SDXL_NEGATIVE_PROMPT,
        )

        results.append({
            "prompt": prompt,
            "image_path": record["image_path"],
            "meta": record,
        })

    return jsonify({"model": "sdxl-web", "results": results})

# -------------------------------------------------------------------
# Entry
# -------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    app.run(host="0.0.0.0", port=port, debug=True)
