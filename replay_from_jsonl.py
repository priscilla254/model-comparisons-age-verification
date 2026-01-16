#!/usr/bin/env python3
"""
replay_from_jsonl.py

Replay semantic draws from generations.jsonl into a target model endpoint
(midjourney / dalle / gpt-image / sdxl-web).

Key idea:
- We DO NOT reuse the saved 'prompt' text.
- We reuse 'draw' (semantic spec), so each model builds its own prompt formatting.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Set, Optional

import requests


DEFAULT_JSONL = Path("research_outputs") / "generations.jsonl"


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://localhost:5001", help="API base URL")
    ap.add_argument(
        "--target",
        required=True,
        choices=["midjourney", "dalle", "gpt-image", "sdxl-web"],
        help="Target model endpoint name (matches /generate/<target>)",
    )
    ap.add_argument(
        "--jsonl",
        default=str(DEFAULT_JSONL),
        help="Path to generations.jsonl",
    )
    ap.add_argument(
        "--source-model",
        default=None,
        help="Only replay records whose record.model == this value (e.g. sdxl-web). If omitted, uses first record per case_id.",
    )
    ap.add_argument(
        "--ethnicity",
        default=None,
        help="Filter by ethnicity (e.g. White). If omitted, processes all ethnicities.",
    )
    ap.add_argument(
        "--gender",
        default=None,
        help="Filter by gender (e.g. female, male). If omitted, processes all genders.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max number of cases to replay (0 = no limit)",
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=15.0,
        help="Seconds to sleep between requests (important for rate limits)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be sent without calling the API",
    )
    args = ap.parse_args()

    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")

    url = f"{args.api_base.rstrip('/')}/generate/{args.target}"

    # Collect all records first, then sort by timestamp
    all_records = list(iter_jsonl(jsonl_path))
    
    # Build set of case_ids that have already been generated for the target model
    # This prevents re-generating the same cases when running the script multiple times
    existing_target_cases: Set[str] = set()
    for rec in all_records:
        if rec.get("model") == args.target:
            case_id = rec.get("case_id")
            if case_id:
                existing_target_cases.add(case_id)
    
    if existing_target_cases:
        print(f"Skipping {len(existing_target_cases)} case(s) already generated for {args.target}")
    
    # Sort by timestamp (ascending - oldest first)
    # Handle missing timestamps by putting them at the end
    def get_timestamp(rec: Dict[str, Any]) -> str:
        ts = rec.get("timestamp", "")
        return ts if ts else "9999-12-31T23:59:59"  # Put missing timestamps at the end
    
    all_records.sort(key=get_timestamp)
    
    seen_cases: Set[str] = set()
    sent = 0

    for rec in all_records:
        case_id = rec.get("case_id")
        model = rec.get("model")
        draw = rec.get("draw")

        if not case_id or not isinstance(draw, dict):
            continue

        # If source-model is specified, only replay from that model.
        if args.source_model is not None:
            if model != args.source_model:
                continue
        else:
            # Otherwise, replay the first occurrence of each case_id (neutral default).
            if case_id in seen_cases:
                continue

        # Skip if this case has already been generated for the target model
        if case_id in existing_target_cases:
            continue

        seen_cases.add(case_id)

        body: Dict[str, Any] = {
            "case_id": case_id,          # <--- add this
            "ethnicity": draw.get("ethnicity"),
            "gender": draw.get("gender"),
            "count": 1,
            "draw": draw,
        }

        # Basic validation
        if not body["ethnicity"] or not body["gender"]:
            continue

        # Filter by ethnicity if specified
        if args.ethnicity is not None:
            if body["ethnicity"] != args.ethnicity:
                continue

        # Filter by gender if specified
        if args.gender is not None:
            if body["gender"] != args.gender:
                continue

        if args.dry_run:
            print(f"[DRY RUN] case={case_id} -> {url}")
            print(json.dumps(body, ensure_ascii=False))
        else:
            print(f"Replaying case={case_id} (from {model}) -> {args.target}")
            # Retry logic for transient connection errors
            max_retries = 3
            retry_delay = 5.0
            for attempt in range(max_retries):
                try:
                    r = requests.post(url, json=body, timeout=180)
                    r.raise_for_status()
                    break  # Success, exit retry loop
                except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)  # Exponential backoff
                        print(f"Connection error (attempt {attempt + 1}/{max_retries}): {str(e)[:100]}")
                        print(f"Retrying in {wait_time:.1f} seconds...")
                        time.sleep(wait_time)
                    else:
                        print("Request failed after all retries:")
                        print(f"Error: {str(e)[:500]}")
                        raise
                except requests.exceptions.HTTPError as e:
                    print("Request failed with HTTP error:")
                    print(f"Status: {r.status_code}")
                    print(r.text[:1000] if hasattr(r, 'text') else str(e))
                    raise
                except Exception as e:
                    print(f"Request failed with unexpected error: {str(e)[:500]}")
                    raise

        sent += 1
        if args.limit and sent >= args.limit:
            break

        time.sleep(args.sleep)

    print(f"Done. Replayed {sent} case(s) to {args.target}.")


if __name__ == "__main__":
    main()
