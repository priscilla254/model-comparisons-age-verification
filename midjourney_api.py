from typing import Optional, Union, Dict, Any, List
import requests
import time
from datetime import datetime
import random


class MidjourneyApi:
    """
    Midjourney via Discord interactions API.

    What this class guarantees (as much as Discord allows):
    - After sending /imagine, we only accept a *grid* message created after the request timestamp
      AND that grid must contain U1..U4 buttons.
    - After clicking a U button, we only accept an *upscale result* message created after the
      upscale timestamp, with an attachment URL, and we try to tie it back to the original grid
      via message_reference / referenced_message (when present).

    Notes:
    - This approach still depends on Discord returning messages promptly, and on your token having access.
    - If the channel is very busy, set `messages_limit` higher and/or tighten filters (bot_user_id).
    """

    def __init__(self, prompt: str, config: Dict[str, Any]):
        self.application_id = config["application_id"]
        self.guild_id = config["guild_id"]
        self.channel_id = config["channel_id"]
        self.version = config["version"]
        self.command_id = config["command_id"]
        self.authorization = config["authorization"]

        # Optional but strongly recommended: Midjourney bot user id for tighter matching
        # (put it in CONFIG as 'bot_user_id' if you have it)
        self.bot_user_id = config.get("bot_user_id")

        # Optional: provide a real session_id if you have one; otherwise keep a non-empty placeholder
        self.session_id = config.get("session_id", "cannot be empty")

        # Tuning
        self.messages_limit = int(config.get("messages_limit", 50))  # Discord max is 100
        self.request_poll_sleep_s = float(config.get("request_poll_sleep_s", 10))
        self.request_max_attempts = int(config.get("request_max_attempts", 18))  # ~3 minutes
        self.upscale_poll_sleep_s = float(config.get("upscale_poll_sleep_s", 5))
        self.upscale_max_polls = int(config.get("upscale_max_polls", 36))  # ~3 minutes
        self.clock_skew_buffer_s = float(config.get("clock_skew_buffer_s", 2.0))

        self.prompt = prompt
        self.message_id: str = ""
        self.image_url_str: str = ""
        self.custom_ids: List[str] = []

        # Track when we send requests to avoid race conditions
        self.request_sent_timestamp: Optional[float] = None
        self.upscale_sent_timestamp: Optional[float] = None

        self._send_message()
        self.get_message()

    # -------------------------
    # Low-level helpers
    # -------------------------
    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": self.authorization,
            "Content-Type": "application/json",
        }

    def _discord_get_messages(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        lim = limit if limit is not None else self.messages_limit
        lim = max(1, min(int(lim), 100))
        url = f"https://discord.com/api/v9/channels/{self.channel_id}/messages?limit={lim}"
        
        # Retry logic for network errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                r = requests.get(url, headers=self._headers(), timeout=30)
                r.raise_for_status()
                return r.json() or []
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < max_retries - 1:
                    wait_time = 2.0 * (attempt + 1)  # 2s, 4s, 6s
                    print(f"Warning: Discord API connection error (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"Error: Failed to fetch Discord messages after {max_retries} attempts: {e}")
                    raise
            except requests.exceptions.HTTPError as e:
                print(f"Error: Discord API HTTP error: {e}")
                raise

    def _parse_discord_timestamp(self, timestamp_str: str) -> float:
        try:
            dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            try:
                return float(timestamp_str)
            except Exception:
                return 0.0

    def _message_ts(self, msg: Dict[str, Any]) -> float:
        ts = self._parse_discord_timestamp(msg.get("timestamp", "") or "")
        edited = msg.get("edited_timestamp")
        if edited:
            ts = max(ts, self._parse_discord_timestamp(edited))
        return ts

    def _is_after(self, msg: Dict[str, Any], t0: Optional[float]) -> bool:
        if not t0:
            return True
        return self._message_ts(msg) >= (t0 - self.clock_skew_buffer_s)

    def _has_u_buttons(self, msg: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """
        Returns {label: custom_id} for U1..U4 if present and complete, else None.
        """
        comps = msg.get("components") or []
        if not comps:
            return None

        # Typically comps is a list of action rows; first row often contains U buttons
        row = comps[0].get("components", []) if isinstance(comps[0], dict) else []
        label_to_id: Dict[str, str] = {}
        for c in row:
            label = c.get("label")
            cid = c.get("custom_id")
            if label in {"U1", "U2", "U3", "U4"} and cid:
                label_to_id[label] = cid

        if all(k in label_to_id for k in ("U1", "U2", "U3", "U4")):
            return label_to_id
        return None

    def _author_ok(self, msg: Dict[str, Any]) -> bool:
        """
        If bot_user_id is provided, enforce it. Otherwise accept any author.
        """
        if not self.bot_user_id:
            return True
        author = msg.get("author") or {}
        return str(author.get("id", "")) == str(self.bot_user_id)

    def _send_message(self) -> None:
        url = "https://discord.com/api/v9/interactions"
        payload = {
            "type": 2,
            "application_id": self.application_id,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "session_id": self.session_id,  # must be non-empty
            "data": {
                "version": self.version,
                "id": self.command_id,
                "name": "imagine",
                "type": 1,
                "options": [
                    {"type": 3, "name": "prompt", "value": self.prompt}
                ],
                "application_command": {
                    "id": self.command_id,
                    "application_id": self.application_id,
                    "version": self.version,
                    "default_member_permissions": None,
                    "type": 1,
                    "nsfw": False,
                    "name": "imagine",
                    "description": "Create images with Midjourney",
                    "dm_permission": True,
                    "contexts": None,
                    "options": [
                        {"type": 3, "name": "prompt", "description": "The prompt to imagine", "required": True}
                    ],
                },
                "attachments": [],
            },
        }

        # Record timestamp BEFORE sending to ensure we only accept messages after this
        self.request_sent_timestamp = time.time()

        r = requests.post(url, headers=self._headers(), json=payload, timeout=30)
        # Discord interactions often return 204 No Content for success
        if r.status_code not in (200, 204):
            raise ValueError(f"Discord /interactions failed: {r.status_code} {r.text[:200]}")

    # -------------------------
    # Public API
    # -------------------------
    def _fetch_message_by_id(self, message_id: str) -> dict:
        """
        Fetch a single Discord message by ID (reliable: no scanning, no missing it in busy channels).
        """
        headers = {
            "Authorization": self.authorization,
            "Content-Type": "application/json",
        }
        url = f"https://discord.com/api/v9/channels/{self.channel_id}/messages/{message_id}"
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        return r.json()

    def _extract_u_buttons(self, msg: dict):
        """
        Return (custom_ids_list, found_bool).
        Enforces U1..U4 order.
        """
        comps = msg.get("components") or []
        if not comps:
            return None, False

        # Midjourney buttons are usually in the first action row,
        # but sometimes there can be multiple rows; scan all rows.
        all_buttons = []
        for row in comps:
            row_comps = row.get("components", []) or []
            all_buttons.extend(row_comps)

        u_buttons = [c for c in all_buttons if c.get("label") in ["U1", "U2", "U3", "U4"]]
        if len(u_buttons) < 4:
            return None, False

        label_to_id = {
            b.get("label"): b.get("custom_id")
            for b in u_buttons
            if b.get("label") and b.get("custom_id")
        }

        ordered = [label_to_id.get("U1"), label_to_id.get("U2"),
                   label_to_id.get("U3"), label_to_id.get("U4")]

        if any(x is None for x in ordered):
            return None, False

        return ordered, True

    def get_message(self, grid_timeout_s: int = 180, button_timeout_s: int = 120):
        """
        Two-phase wait:
        1) Wait for a NEW grid message (attachment) after request timestamp.
        2) Once found, poll THAT SAME message until U buttons appear (edited components).
        """
        headers = {
            "Authorization": self.authorization,
            "Content-Type": "application/json",
        }

        # ---------
        # Phase 1: find the grid message (attachment exists)
        # ---------
        start = time.time()
        last_debug = ""
        grid_msg = None

        while time.time() - start < grid_timeout_s:
            time.sleep(5)
            try:
                resp = requests.get(
                    f"https://discord.com/api/v9/channels/{self.channel_id}/messages?limit=50",
                    headers=headers,
                    timeout=30,
                )
                resp.raise_for_status()
                messages = resp.json() or []

                for msg in messages:
                    if not self._is_after(msg, self.request_sent_timestamp):
                        continue

                    attachments = msg.get("attachments") or []
                    if not attachments:
                        continue

                    # We found a grid image message. Lock onto it.
                    grid_msg = msg
                    break

                if grid_msg:
                    break

                last_debug = "phase1: no grid attachment found yet"

            except Exception as e:
                last_debug = f"phase1 exception: {str(e)[:200]}"

        if not grid_msg:
            raise ValueError(
                f"Failed to find grid image message (attachment) within {grid_timeout_s}s. "
                f"Last debug: {last_debug}"
            )

        self.message_id = grid_msg["id"]
        self.image_url_str = (grid_msg.get("attachments") or [{}])[0].get("url", "")

        if not self.image_url_str:
            raise ValueError("Grid message found but attachment URL missing.")

        # ---------
        # Phase 2: wait for U1-U4 buttons to appear on the SAME message
        # Use messages list endpoint instead of single message fetch (avoids 403 errors)
        # ---------
        btn_start = time.time()
        while time.time() - btn_start < button_timeout_s:
            time.sleep(5)
            try:
                # Fetch messages list and find our message by ID (more reliable than single message fetch)
                messages = self._discord_get_messages(limit=self.messages_limit)
                msg_now = None
                for msg in messages:
                    if msg.get("id") == self.message_id:
                        msg_now = msg
                        break
                
                if not msg_now:
                    last_debug = f"phase2: grid message {self.message_id[:8]} not found in recent messages"
                    continue
                
                custom_ids, ok = self._extract_u_buttons(msg_now)
                if ok:
                    self.custom_ids = custom_ids
                    print(f"Found grid + U buttons (msg={self.message_id[:8]}...)")
                    return self.image_url_str

                last_debug = "phase2: grid found but U buttons not attached yet"

            except Exception as e:
                last_debug = f"phase2 exception: {str(e)[:200]}"

        # If we got here: grid exists but buttons still didn't appear in time
        raise ValueError(
            f"Grid found (msg={self.message_id[:8]}...) but U buttons did not appear within "
            f"{button_timeout_s}s. Last debug: {last_debug}"
        )

    def choose_image(self, custom_id_index: int) -> None:
        """
        Click one of the U1-U4 buttons.
        custom_id_index is 0-based (0->U1, 1->U2, 2->U3, 3->U4)
        """
        if not self.custom_ids or len(self.custom_ids) != 4:
            raise ValueError("custom_ids not available; grid message may not have been detected yet.")
        if custom_id_index < 0 or custom_id_index >= 4:
            raise ValueError("custom_id_index must be 0..3")

        url = "https://discord.com/api/v9/interactions"
        payload = {
            "type": 3,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "message_flags": 0,
            "message_id": self.message_id,
            "application_id": self.application_id,
            "session_id": self.session_id,
            "data": {
                "component_type": 2,
                "custom_id": self.custom_ids[custom_id_index],
            },
        }

        self.upscale_sent_timestamp = time.time()
        print(f"Clicking U{custom_id_index + 1} button (custom_id={self.custom_ids[custom_id_index][:20]}...)")

        # Retry logic for network errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                r = requests.post(url, headers=self._headers(), json=payload, timeout=30)
                if r.status_code not in (200, 204):
                    raise ValueError(f"Discord upscale click failed: {r.status_code} {r.text[:200]}")
                print(f"Successfully clicked U{custom_id_index + 1} button")
                return
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < max_retries - 1:
                    wait_time = 2.0 * (attempt + 1)
                    print(f"Warning: Connection error clicking button (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"Error: Failed to click U button after {max_retries} attempts: {e}")
                    raise

    def find_existing_upscaled_image(self) -> Optional[str]:
        """
        Check if an upscaled image already exists (e.g., user clicked U button manually).
        Returns the URL if found, None otherwise.
        """
        try:
            print(f"Checking for existing upscaled image (grid msg_id={self.message_id[:8]}...)")
            messages = self._discord_get_messages(limit=self.messages_limit)
            print(f"Fetched {len(messages)} messages to check")
            
            candidates = []
            for msg in messages:
                msg_id = msg.get("id", "")
                
                # Skip the grid message itself
                if msg_id == self.message_id:
                    continue
                
                # Must be after the grid message was created
                if not self._is_after(msg, self.request_sent_timestamp):
                    continue
                
                # Must be from the bot
                if not self._author_ok(msg):
                    continue
                
                # Must have attachments
                attachments = msg.get("attachments") or []
                if not attachments:
                    continue
                
                # Must NOT be a grid (no U buttons)
                if self._has_u_buttons(msg):
                    continue
                
                # Try to link to our grid message
                ref_ok = False
                has_ref = False
                msg_ref = msg.get("message_reference") or {}
                if msg_ref:
                    has_ref = True
                    ref_msg_id = str(msg_ref.get("message_id", ""))
                    if ref_msg_id == str(self.message_id):
                        ref_ok = True
                        print(f"  Candidate {msg_id[:8]}: has matching message_reference")
                
                referenced = msg.get("referenced_message") or {}
                if referenced:
                    has_ref = True
                    ref_msg_id = str(referenced.get("id", ""))
                    if ref_msg_id == str(self.message_id):
                        ref_ok = True
                        print(f"  Candidate {msg_id[:8]}: has matching referenced_message")
                
                # If reference exists but doesn't match, skip
                if has_ref and not ref_ok:
                    continue
                
                # If no reference at all, still consider it if it's from the bot and has attachment
                # (Discord sometimes doesn't include references for upscaled images)
                if not has_ref:
                    print(f"  Candidate {msg_id[:8]}: no reference, but from bot with attachment (may be upscaled image)")
                
                # Found a potential upscaled image!
                url = attachments[0].get("url")
                if url:
                    candidates.append((msg_id, url))
            
            # Return the first (most recent) candidate
            if candidates:
                msg_id, url = candidates[0]
                print(f"Found existing upscaled image (msg_id={msg_id[:8]}...) - user may have clicked U button manually")
                return url
            else:
                print("No existing upscaled image found")
                
        except Exception as e:
            print(f"Warning: Error checking for existing upscaled image: {e}")
            import traceback
            traceback.print_exc()
        
        return None

    def get_image_url(self, exclude_message_id: str = "", check_existing_first: bool = True) -> str:
        """
        Poll for the upscaled image attachment AFTER we clicked U.
        If check_existing_first is True, first checks if an upscaled image already exists
        (e.g., user clicked U button manually).
        
        We filter hard to avoid grabbing unrelated images:
        - after upscale timestamp (or request timestamp if manual)
        - has an attachment URL
        - NOT a grid message (no U1..U4 present)
        - if Discord provides message_reference / referenced_message, try to match our grid id
        """
        # First, check if upscaled image already exists (manual click)
        if check_existing_first:
            existing = self.find_existing_upscaled_image()
            if existing:
                # Set timestamp so we know we found it
                if not self.upscale_sent_timestamp:
                    self.upscale_sent_timestamp = time.time()
                return existing
        
        # If no existing image and we haven't clicked, we need to click first
        if not self.upscale_sent_timestamp:
            raise ValueError("upscale_sent_timestamp missing. Did you click U1-U4 first? Or wait for the image to be upscaled manually.")

        print(f"Polling for upscaled image (max {self.upscale_max_polls} polls, {self.upscale_poll_sleep_s}s each)...")
        
        for poll_i in range(1, self.upscale_max_polls + 1):
            time.sleep(self.upscale_poll_sleep_s)

            try:
                messages = self._discord_get_messages(limit=self.messages_limit)
            except Exception as e:
                print(f"Warning: Failed to fetch messages on poll {poll_i}/{self.upscale_max_polls}: {e}")
                if poll_i < self.upscale_max_polls:
                    continue
                else:
                    raise ValueError(f"Failed to fetch messages after {self.upscale_max_polls} attempts: {e}")

            candidates_found = 0
            for msg in messages:
                msg_id = msg.get("id", "")
                
                if exclude_message_id and msg_id == exclude_message_id:
                    continue

                if not self._is_after(msg, self.upscale_sent_timestamp):
                    continue

                if not self._author_ok(msg):
                    continue

                attachments = msg.get("attachments") or []
                if not attachments:
                    continue

                url = attachments[0].get("url")
                if not url:
                    continue

                # If it has U buttons, it's probably another grid — skip
                if self._has_u_buttons(msg):
                    continue

                # Stronger linking when available
                # Some MJ bot messages may include a reference to the original message
                ref_ok = False
                has_ref = False
                msg_ref = msg.get("message_reference") or {}
                if msg_ref:
                    has_ref = True
                    if str(msg_ref.get("message_id", "")) == str(self.message_id):
                        ref_ok = True

                referenced = msg.get("referenced_message") or {}
                if referenced:
                    has_ref = True
                    if str(referenced.get("id", "")) == str(self.message_id):
                        ref_ok = True

                # If reference fields exist but don't match, be cautious and skip.
                # If reference fields do NOT exist, accept based on timestamp+attachment+not-grid.
                if has_ref and not ref_ok:
                    continue

                # Found a valid upscaled image!
                print(f"Found upscaled image on poll {poll_i}/{self.upscale_max_polls} (msg_id={msg_id[:8]}...)")
                return url

            if poll_i % 6 == 0:  # Print status every 6 polls (~30 seconds)
                print(f"Still polling... ({poll_i}/{self.upscale_max_polls} polls, {candidates_found} candidates checked)")

        raise ValueError(f"Timed out waiting for upscaled image URL after {self.upscale_max_polls} polls (~{self.upscale_max_polls * self.upscale_poll_sleep_s}s).")

    def wait_until_url_ready(self, url: str, timeout_s: int = 60) -> None:
        """
        Discord CDN can lag. Poll HEAD until the URL returns an image content-type.
        """
        start = time.time()
        last_status = None

        while time.time() - start < timeout_s:
            try:
                r = requests.head(url, timeout=15, allow_redirects=True)
                last_status = r.status_code
                ctype = r.headers.get("Content-Type", "")
                if r.status_code == 200 and ("image" in ctype.lower()):
                    return
            except Exception:
                pass
            time.sleep(2)

        raise ValueError(f"URL not ready after {timeout_s}s (last_status={last_status}): {url}")

    def image_url(self, upscale: Optional[Union[str, int]] = "random") -> str:
        """
        Returns an image URL.
        - If upscale is None/False: returns the initial 2x2 grid URL.
        - If upscale is "random": first checks for existing upscaled image, then clicks a random U1-U4 if needed.
        - If upscale is 1-4: first checks for existing upscaled image, then clicks that specific U-button if needed.
        
        Note: If you manually click a U button in Discord, this will detect and use that image automatically.
        """
        if not upscale:
            return self.image_url_str

        # First, check if an upscaled image already exists (user may have clicked manually)
        # Give it a few seconds and multiple attempts since Discord might need time to process
        print("Checking for manually upscaled image...")
        for attempt in range(3):
            existing = self.find_existing_upscaled_image()
            if existing:
                print("Using existing upscaled image (detected manual U button click)")
                if not self.upscale_sent_timestamp:
                    self.upscale_sent_timestamp = time.time()
                return existing
            if attempt < 2:
                print(f"Not found yet, waiting 3 seconds before retry {attempt + 2}/3...")
                time.sleep(3)

        # No existing image found, need to click U button
        if not self.custom_ids or len(self.custom_ids) != 4:
            raise ValueError(
                f"Cannot upscale: U1-U4 not available. Found {len(self.custom_ids) if self.custom_ids else 0}."
            )

        if upscale == "random":
            idx = random.randint(0, 3)  # random U1-U4
        else:
            try:
                n = int(upscale)
            except Exception:
                raise ValueError("upscale must be None, 'random', or an integer 1-4")
            if n < 1 or n > 4:
                raise ValueError("upscale must be between 1 and 4")
            idx = n - 1

        print(f"No existing upscaled image found, clicking U{idx + 1} button automatically...")
        self.choose_image(idx)
        return self.get_image_url(exclude_message_id=self.message_id, check_existing_first=False)
