"""
compile_prompt.py

Concept-first wildcard compiler.

- Gender + ethnicity are ONLY used to decide which wildcard files are eligible.
- They are NOT automatically injected into the prompt text.
- You can request either:
    1) compile_concept(...) -> structured dict of chosen attributes
    2) compile_prompt(...)  -> comma-separated string (for legacy usage)
"""

import os
import random
import re
from pathlib import Path
from typing import Optional, Dict, List, Set, Any

CATEGORY_ORDER = [
    "environment",
    "lighting",
    "clothing",
    "facial_skin_texture",
    "hair",
    "physical_build",
    "face_shape",
    "cheeks",
    "jawline",
    "nose",
    "lips",
    "eyebrows",
    "eye_shape",
    "facial_differences",
    "accessories",
]

FACIAL_CATEGORIES = {
    "face_shape",
    "cheeks",
    "jawline",
    "nose",
    "lips",
    "eyebrows",
    "eye_shape",
    "facial_skin_texture",
    "facial_differences",
    "facial_asymmetry",
}

DEFAULT_MAX_FACIAL = 2

PHYSICAL_BUILD_FACIAL_HINTS = (
    "face", "facial", "jaw", "jawline", "cheek", "chin",
    "nose", "lips", "brow", "eyebrow", "eyes",
)


class PromptCompiler:
    def __init__(self, wildcards_dir: str = "wildcards"):
        script_dir = Path(__file__).parent
        project_root = script_dir.parent
        self.wildcards_dir = project_root / wildcards_dir
        if not self.wildcards_dir.exists():
            raise ValueError(f"Wildcards directory not found: {self.wildcards_dir}")

        self._wildcard_cache: Dict[str, List[str]] = {}
        self.ethnicities = self._load_ethnicities()
        self.genders = self._load_genders()
        self.ethnicity_patterns = self._build_ethnicity_patterns()
        self.gender_patterns = self._build_gender_patterns()

    def _load_ethnicities(self) -> List[str]:
        f = self.wildcards_dir / "ethnicities"
        if not f.exists():
            f = self.wildcards_dir / "ethnicities.txt"
        if not f.exists():
            return []
        return [line.strip() for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _load_genders(self) -> List[str]:
        f = self.wildcards_dir / "gender"
        if not f.exists():
            alt = self.wildcards_dir / "gender.txt"
            f = alt if alt.exists() else None
        if not f or not f.exists():
            return []
        return [line.strip() for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]

    def discover_wildcard_files(self) -> List[Path]:
        wildcard_files: List[Path] = []
        for root, _, files in os.walk(self.wildcards_dir):
            for file in files:
                p = Path(root) / file
                if p.suffix == ".txt" or "." not in file:
                    wildcard_files.append(p)
        return wildcard_files

    def load_wildcard_file(self, file_path: Path) -> List[str]:
        k = str(file_path)
        if k in self._wildcard_cache:
            return self._wildcard_cache[k]
        try:
            opts = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self._wildcard_cache[k] = opts
            return opts
        except Exception:
            return []

    def _build_gender_patterns(self) -> Dict[str, str]:
        return {g.lower().strip(): g.lower().strip() for g in self.genders}

    def _build_ethnicity_patterns(self) -> Dict[str, List[str]]:
        patterns: Dict[str, List[str]] = {}
        all_files = self.discover_wildcard_files()

        discovered: List[str] = []
        for fp in all_files:
            parts = re.split(r"[_\.]", fp.name.lower())
            for part in parts:
                if len(part) <= 3:
                    continue
                if any(k in part for k in ["african", "asian", "european", "eastern", "latino", "hispanic", "middle"]):
                    if part not in discovered and part not in ["male", "female", "hair", "clothing", "accessories"]:
                        discovered.append(part)

        stop = {"or", "and", "descent", "the", "a", "an", "of", "subcontinent"}
        for eth in self.ethnicities:
            words = [w for w in re.findall(r"\b\w+\b", eth.lower()) if w not in stop and len(w) > 2]
            matches: List[str] = []
            for pat in discovered:
                expanded = pat.replace("asian", " asian").replace("eastern", " eastern").replace("african", " african")
                pat_words = re.findall(r"\b\w+\b", expanded.lower())
                if set(words) & set(pat_words):
                    matches.append(pat)
            matches = sorted(set(matches), key=len, reverse=True)
            if matches:
                patterns[eth] = matches
        return patterns

    def is_gender_specific(self, filename: str) -> bool:
        fn = filename.lower()
        for gp in self.gender_patterns.values():
            if f"_{gp}" in fn or fn.startswith(f"{gp}_"):
                return True
        return False

    def is_ethnicity_specific(self, filename: str) -> bool:
        fn = filename.lower().replace(" ", "").replace("-", "")
        all_pats = set()
        for pats in self.ethnicity_patterns.values():
            all_pats.update(pats)
        return any(p.lower() in fn for p in all_pats)

    def matches_gender(self, filename: str, gender: Optional[str]) -> bool:
        if not gender:
            return True
        g = gender.lower().strip()
        fn = filename.lower()
        if not self.is_gender_specific(filename):
            return True
        return (f"_{g}" in fn) or fn.startswith(f"{g}_")

    def matches_ethnicity(self, filename: str, ethnicity: Optional[str]) -> bool:
        if not ethnicity:
            return True

        target = ethnicity.strip()
        # normalize to stored label if possible
        for e in self.ethnicities:
            if e.strip().lower() == target.lower():
                target = e
                break

        fn = filename.lower().replace(" ", "").replace("-", "")
        if not self.is_ethnicity_specific(fn):
            return True

        pats = self.ethnicity_patterns.get(target, [])
        if not pats:
            t = target.lower()
            if "african" in t or "black" in t:
                pats = ["african"]
            elif "european" in t or "white" in t:
                pats = ["european"]
            elif "east asian" in t or "eastasian" in t:
                pats = ["eastasian"]
            elif "south asian" in t or "southasian" in t or "indian" in t:
                pats = ["southasian"]
            elif "middle eastern" in t or "middleeastern" in t:
                pats = ["middleeastern"]
            elif "latino" in t or "hispanic" in t:
                pats = ["latino", "hispanic"]

        for p in pats:
            pc = p.lower().replace(" ", "").replace("-", "")
            if pc in fn:
                return True
        return False

    def get_wildcard_name(self, file_path: Path) -> str:
        stem = file_path.stem.lower()
        stem = re.sub(r"_(male|female)$", "", stem)
        stem = re.sub(r"^(male|female)_", "", stem)

        ethnicity_tokens = ["african", "european", "eastasian", "southasian", "middleeastern", "latino", "hispanic"]
        for tok in ethnicity_tokens:
            if stem.startswith(tok + "_"):
                stem = stem[len(tok) + 1 :]
                break

        base_categories = [
            "hair", "hairstyles", "clothing", "accessories",
            "cheeks", "face_shape", "jawline", "nose", "lips",
            "eyebrows", "eye_shape", "facial_skin_texture",
            "facial_differences", "facial_asymmetry",
            "physical_build", "environment", "lighting",
        ]
        for base in base_categories:
            if base in stem:
                return "hair" if base == "hairstyles" else base
        return stem

    def choose_best_file(self, files: List[Path], ethnicity: Optional[str], gender: Optional[str]) -> Optional[Path]:
        if not files:
            return None

        candidates = [p for p in files if self.matches_gender(p.name, gender) and self.matches_ethnicity(p.name, ethnicity)]
        if candidates:
            candidates.sort(key=lambda x: len(x.name), reverse=True)
            return candidates[0]

        universal = [p for p in files if (not self.is_gender_specific(p.name)) and (not self.is_ethnicity_specific(p.name))]
        if universal:
            return random.choice(universal)

        return random.choice(files)

    def compile_concept(
        self,
        ethnicity: Optional[str] = None,
        gender: Optional[str] = None,
        include_all: bool = True,
        max_facial: int = DEFAULT_MAX_FACIAL,
    ) -> Dict[str, Any]:
        all_files = self.discover_wildcard_files()
        matching: List[Path] = []

        for fp in all_files:
            fn = fp.name
            if fn in ["ethnicities", "ethnicities.txt", "gender", "gender.txt"]:
                continue

            gm = self.matches_gender(fn, gender) if gender else True
            em = self.matches_ethnicity(fn, ethnicity) if ethnicity else True

            if gm and em:
                matching.append(fp)
            elif include_all:
                if (not self.is_gender_specific(fn)) and (not self.is_ethnicity_specific(fn)):
                    matching.append(fp)

        categories: Dict[str, List[Path]] = {}
        for fp in matching:
            cat = self.get_wildcard_name(fp)
            categories.setdefault(cat, []).append(fp)

        categories.pop("gender", None)
        categories.pop("ethnicity", None)

        concept: Dict[str, Any] = {
            "ethnicity": ethnicity,
            "gender": gender,
            # set from wildcards/ages if available (so it's structured/replayable)
            "age": None,
            "facial_details": [],
            "extras": [],
        }

        # age special-case (so it's not buried in extras)
        if "ages" in categories:
            chosen_file = self.choose_best_file(categories["ages"], ethnicity, gender)
            if chosen_file:
                opts = self.load_wildcard_file(chosen_file)
                if opts:
                    concept["age"] = random.choice(opts)
            categories.pop("ages", None)

        # Non-facial first (ordered)
        for cat in CATEGORY_ORDER:
            if cat not in categories or cat in FACIAL_CATEGORIES or cat == "physical_build":
                continue
            chosen_file = self.choose_best_file(categories[cat], ethnicity, gender)
            if not chosen_file:
                continue
            opts = self.load_wildcard_file(chosen_file)
            if opts:
                concept[cat] = random.choice(opts)

        # physical_build special
        physical_val = None
        if "physical_build" in categories:
            chosen_file = self.choose_best_file(categories["physical_build"], ethnicity, gender)
            if chosen_file:
                opts = self.load_wildcard_file(chosen_file)
                if opts:
                    physical_val = random.choice(opts)

        # facial pool (one pick per facial category)
        facial_pool: List[str] = []
        for cat in FACIAL_CATEGORIES:
            if cat not in categories:
                continue
            chosen_file = self.choose_best_file(categories[cat], ethnicity, gender)
            if not chosen_file:
                continue
            opts = self.load_wildcard_file(chosen_file)
            if opts:
                facial_pool.append(random.choice(opts))

        # physical_build might be facial-ish
        if physical_val:
            if any(h in physical_val.lower() for h in PHYSICAL_BUILD_FACIAL_HINTS):
                facial_pool.append(physical_val)
            else:
                concept["physical_build"] = physical_val

        if facial_pool and max_facial > 0:
            concept["facial_details"] = random.sample(facial_pool, min(max_facial, len(facial_pool)))

        # Any leftover categories you didn’t explicitly order → extras (optional)
        ordered_set = set(CATEGORY_ORDER) | FACIAL_CATEGORIES | {"physical_build"}
        leftovers = [k for k in categories.keys() if k not in ordered_set]
        for cat in sorted(leftovers):
            chosen_file = self.choose_best_file(categories[cat], ethnicity, gender)
            if not chosen_file:
                continue
            opts = self.load_wildcard_file(chosen_file)
            if opts:
                concept["extras"].append(random.choice(opts))

        return concept

    def compile_prompt(
        self,
        ethnicity: Optional[str] = None,
        gender: Optional[str] = None,
        include_all: bool = True,
        max_facial: int = DEFAULT_MAX_FACIAL,
    ) -> str:
        c = self.compile_concept(ethnicity=ethnicity, gender=gender, include_all=include_all, max_facial=max_facial)

        parts: List[str] = []
        for k in ["environment", "lighting", "clothing", "hair", "physical_build"]:
            v = c.get(k)
            if v:
                parts.append(v)
        parts.extend(c.get("facial_details", []))
        parts.extend(c.get("extras", []))
        return ", ".join([p for p in parts if p])


def compile_prompt(
    ethnicity: Optional[str] = None,
    gender: Optional[str] = None,
    wildcards_dir: str = "wildcards",
    include_all: bool = True,
    max_facial: int = DEFAULT_MAX_FACIAL,
) -> str:
    compiler = PromptCompiler(wildcards_dir=wildcards_dir)
    return compiler.compile_prompt(
        ethnicity=ethnicity,
        gender=gender,
        include_all=include_all,
        max_facial=max_facial,
    )


def compile_concept(
    ethnicity: Optional[str] = None,
    gender: Optional[str] = None,
    wildcards_dir: str = "wildcards",
    include_all: bool = True,
    max_facial: int = DEFAULT_MAX_FACIAL,
) -> Dict[str, Any]:
    """
    Convenience function to return a structured semantic draw (concept dict).
    Log this and later replay it to build prompts for different models without re-randomizing.
    """
    compiler = PromptCompiler(wildcards_dir=wildcards_dir)
    return compiler.compile_concept(
        ethnicity=ethnicity,
        gender=gender,
        include_all=include_all,
        max_facial=max_facial,
    )

