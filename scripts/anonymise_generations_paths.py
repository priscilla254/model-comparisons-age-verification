#!/usr/bin/env python3
"""
Anonymise image_path in generations.jsonl by replacing absolute paths with
relative paths (research_outputs/...). Removes usernames and machine-specific
paths for publication.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
GENERATIONS = ROOT / "research_outputs" / "generations.jsonl"


def anonymise_path(path: str) -> str:
    """Convert absolute path to relative research_outputs/... path."""
    # Normalise separators
    path = path.replace("\\", "/")
    # Find research_outputs - keep from there onwards
    match = re.search(r"research_outputs/.*", path, re.IGNORECASE)
    if match:
        return match.group(0)
    # Fallback: if path already relative, return as-is
    if "research_outputs" in path.lower():
        return path
    return path


def main():
    if not GENERATIONS.exists():
        raise SystemExit(f"File not found: {GENERATIONS}")

    lines = []
    updated = 0
    with open(GENERATIONS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                lines.append(line)
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue

            if "image_path" in obj:
                old_path = obj["image_path"]
                new_path = anonymise_path(old_path)
                if new_path != old_path:
                    obj["image_path"] = new_path
                    updated += 1
                lines.append(json.dumps(obj, ensure_ascii=False))
            else:
                lines.append(line)

    with open(GENERATIONS, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        if lines and not lines[-1].endswith("\n"):
            f.write("\n")

    print(f"Anonymised {updated} image_path entries in {GENERATIONS}")


if __name__ == "__main__":
    main()
