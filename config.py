# Configuration file with necessary IDs and authorization token
# Loads from environment variables for security
import os
from dotenv import load_dotenv

load_dotenv()

CONFIG = {
    "application_id": os.getenv('DISCORD_APPLICATION_ID'),
    "guild_id": os.getenv('DISCORD_GUILD_ID'),
    "channel_id": os.getenv('DISCORD_CHANNEL_ID'),
    "version": os.getenv('DISCORD_VERSION'),
    "command_id": os.getenv('DISCORD_COMMAND_ID'),
    "authorization": os.getenv('DISCORD_AUTHORIZATION')
}

# Validate that all required environment variables are set
required_keys = ['application_id', 'guild_id', 'channel_id', 'version', 'command_id', 'authorization']
missing_vars = []

for key in required_keys:
    env_var_name = f'DISCORD_{key.upper()}' if key != 'authorization' else 'DISCORD_AUTHORIZATION'
    if not CONFIG.get(key):
        missing_vars.append(env_var_name)

if missing_vars:
    print("Warning: Some Discord/Midjourney environment variables are missing.")
    print(f"Missing: {', '.join(missing_vars)}")
    print("The application may not work until these are set in your .env file.")
    print("See .env.example and API_KEYS_SETUP.md for instructions.")
    # Don't raise error, just warn - allows app to start for testing other features