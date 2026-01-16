import os
from dotenv import load_dotenv
from midjourney_api import MidjourneyApi
from config import CONFIG

load_dotenv()

def main():
    print("🔍 Testing Midjourney API integration...\n")

    test_prompt = "a test image for api validation"

    try:
        mj = MidjourneyApi(test_prompt, CONFIG)

        print("⏳ Sending prompt to Midjourney...")
        url = mj.image_url()

        if url:
            print("\n✅ Success! Midjourney returned an image URL:")
            print(url)
        else:
            print("\n❌ Failed to retrieve an image URL.")
            print("Check if Midjourney posted in your channel.")

    except Exception as e:
        print(f"\n❌ Error occurred:\n{e}")

if __name__ == "__main__":
    main()
