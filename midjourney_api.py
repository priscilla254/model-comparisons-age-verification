from typing import Optional, Union
import requests
import time

class MidjourneyApi():
    def __init__(self, prompt, config):
        self.application_id = config['application_id']
        self.guild_id = config['guild_id']
        self.channel_id = config['channel_id']
        self.version = config['version']
        self.command_id = config['command_id']
        self.authorization = config['authorization']
        self.prompt = prompt
        self.message_id = ""
        self.image_url_str = ""
        self.custom_ids = []
        self.send_message()
        self.get_message()

    def send_message(self):
        url = "https://discord.com/api/v9/interactions"
        data = {
            "type": 2,
            "application_id": self.application_id,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "session_id": "cannot be empty",
            "data": {
                "version": self.version,
                "id": self.command_id,
                "name": "imagine",
                "type": 1,
                "options": [
                    {
                        "type": 3,
                        "name": "prompt",
                        "value": self.prompt
                    }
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
                        {
                            "type": 3,
                            "name": "prompt",
                            "description": "The prompt to imagine",
                            "required": True
                        }
                    ]
                },
                "attachments": []
            },
        }
        headers = {
            'Authorization': self.authorization,
            'Content-Type': 'application/json',
        }
        requests.post(url, headers=headers, json=data)

    def get_message(self):
        headers = {
            'Authorization': self.authorization,
            "Content-Type": "application/json",
        }
        # Wait for message with upscale buttons (U1-U4)
        max_attempts = 12  # Increased from 6 to 12 (up to 6 minutes)
        for attempt in range(max_attempts):
            time.sleep(5)
            try:
                response = requests.get(f'https://discord.com/api/v9/channels/{self.channel_id}/messages', headers=headers)
                response.raise_for_status()
                messages = response.json()
                if not messages:
                    continue
                most_recent_message = messages[0]
                self.message_id = most_recent_message['id']
                
                # Check if message has components (upscale buttons)
                if 'components' in most_recent_message and len(most_recent_message['components']) > 0:
                    components = most_recent_message['components'][0].get('components', [])
                    buttons = [comp for comp in components if 'label' in comp and comp['label'] in ['U1', 'U2', 'U3', 'U4']]
                    if buttons:
                        self.custom_ids = [button['custom_id'] for button in buttons]
                        if len(self.custom_ids) == 4:  # Validate we have all 4 buttons
                            break
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise ValueError(f"Failed to find upscale buttons after {max_attempts} attempts: {str(e)}")
                continue
        
        # Validate custom_ids were found
        if not self.custom_ids or len(self.custom_ids) != 4:
            raise ValueError(f"Upscale buttons not available. Found {len(self.custom_ids) if self.custom_ids else 0} buttons, expected 4.")
        
        # Get the grid image URL (we'll use this as fallback reference, but won't return it)
        for _ in range(3):
            time.sleep(5)
            try:
                response = requests.get(f'https://discord.com/api/v9/channels/{self.channel_id}/messages', headers=headers)
                response.raise_for_status()
                messages = response.json()
                most_recent_message = messages[0]
                if 'attachments' in most_recent_message and len(most_recent_message['attachments']) > 0:
                    self.image_url_str = most_recent_message['attachments'][0]['url']
                    break
            except Exception as e:
                if _ == 2:  # Last attempt
                    raise ValueError(f"Error fetching grid image URL: {str(e)}")
        return self.image_url_str
    
    def choose_image(self, custom_id_index: int):
        """
        Click one of the U1-U4 buttons.
        custom_id_index is 0-based (0->U1, 1->U2, 2->U3, 3->U4)
        """
        if not self.custom_ids or custom_id_index < 0 or custom_id_index >= len(self.custom_ids):
            raise ValueError("Invalid upscale index or custom_ids not available yet.")
        url = "https://discord.com/api/v9/interactions"
        headers = {
            "Authorization": self.authorization,
            "Content-Type": "application/json",
        }
        data = {
            "type": 3,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "message_flags": 0,
            "message_id": self.message_id,
            "application_id": self.application_id,
            "session_id": "cannot be empty",
            "data": {
                "component_type": 2,
                "custom_id": self.custom_ids[custom_id_index],
            }
        }
        requests.post(url, headers=headers, json=data)
    
    def get_image_url(self, exclude_message_id: str = "") -> str:
        """
        Poll for the next message with an attachment URL.
        If exclude_message_id is provided, skip that message id (useful to avoid returning the grid).
        """
        headers = {
            'Authorization': self.authorization,
            "Content-Type": "application/json",
        }
        for _ in range(18):  # up to ~90s
            time.sleep(5)
            try:
                response = requests.get(f'https://discord.com/api/v9/channels/{self.channel_id}/messages', headers=headers)
                messages = response.json()
                for msg in messages[:10]:
                    if exclude_message_id and msg.get("id") == exclude_message_id:
                        continue
                    attachments = msg.get("attachments") or []
                    if attachments and attachments[0].get("url"):
                        self.image_url_str = attachments[0]["url"]
                        return self.image_url_str
            except Exception as e:
                raise ValueError(f"Error fetching image URL: {str(e)}")
        raise ValueError("Timed out waiting for upscaled image URL.")

    def image_url(self, upscale: Optional[Union[str, int]] = "random") -> str:
        """
        Returns an image URL.
        - If upscale is None/False: returns the initial 2x2 grid URL.
        - If upscale is "random": clicks a random U1-U4 and returns the upscaled image URL.
        - If upscale is 1-4: clicks that specific U-button and returns the upscaled image URL.
        
        Raises ValueError if upscale buttons are not available.
        """
        if not upscale:
            return self.image_url_str

        # Validate that custom_ids are available before attempting upscale
        if not self.custom_ids or len(self.custom_ids) != 4:
            raise ValueError(
                f"Cannot upscale: upscale buttons not available. "
                f"Found {len(self.custom_ids) if self.custom_ids else 0} buttons, expected 4. "
                f"This usually means Midjourney hasn't finished generating the grid yet."
            )

        # Decide which U button to click
        if upscale == "random":
            idx = int(time.time()) % 4  # deterministic-ish without importing random
        else:
            try:
                n = int(upscale)
            except Exception:
                raise ValueError("upscale must be None, 'random', or an integer 1-4")
            if n < 1 or n > 4:
                raise ValueError("upscale must be between 1 and 4")
            idx = n - 1

        # Validate index is within bounds
        if idx < 0 or idx >= len(self.custom_ids):
            raise ValueError(f"Invalid upscale index {idx}. Must be between 0 and {len(self.custom_ids) - 1}.")

        # Click the button and poll for the next attachment URL (not the grid)
        self.choose_image(idx)
        return self.get_image_url(exclude_message_id=self.message_id)