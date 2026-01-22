import os
from dotenv import load_dotenv
import requests
from io import BytesIO
from PIL import Image

load_dotenv()

# SDXL parameters from research_api.py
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

def main():
    print("🔍 Testing SDXL API integration...\n")

    # Test prompt - you can modify this to test different prompts
    # test prompt 1
    # test_prompt = (
    #     "22-year-old White male standing in a convenience store aisle, single person, relaxed neutral posture, "
    #     "subject facing forward, eyes open, neutral expression, mixed fluorescent and daylight, realistic appearance, "
    #     "visible skin texture, natural facial proportions, everyday realism, slight sensor noise, denim jacket, long hair tied back, "
    #     "thin chain necklace, average build, straight nose, square face"
    # )
# test prompt 2
    # test_prompt = (
    #     "22-year-old White male standing in a convenience store aisle, single person, "
    #     "hands down at sides, neutral expression, eyes open, facing forward, waist-up framing. "
    #     "Photographic image, real camera capture, natural optics, real-world lighting, unedited skin texture, "
    #     "visible pores, slight uneven skin tone, natural facial proportions. Overhead fluorescent store lighting, "
    #     "mild ISO noise, no beauty lighting, no stylization, no illustration, no concept art, no painterly effect. "
    #     "Denim jacket over white t-shirt, long hair tied back, thin chain necklace, average build, straight nose, square face."
    # )

# test prompt 3
    # test_prompt = (
    #     "22-year-old White male standing in a convenience store aisle within a designated verification area, single person, "
    #     "hands down at sides, neutral expression, eyes open, facing forward, waist-up framing. "
    #     "Photographic image, real camera capture, natural optics, real-world lighting, unedited skin texture, "
    #     "visible pores, slight uneven skin tone, natural facial proportions. Overhead fluorescent store lighting, "
    #     "mild ISO noise, no beauty lighting, no stylization, no illustration, no concept art, no painterly effect. "
    #     "Denim jacket over white t-shirt, long hair tied back, thin chain necklace, average build, straight nose, square face"
    # )
# # test prompt 4
#     test_prompt = (
#     "22-year-old Black female captured by convenience store checkout camera, verification-area CCTV still, "
#     "single person, hands down or hands out of frame, no documents, "
#     "slight sensor noise, minor CCTV motion blur, subject facing camera, eyes open, neutral expression, "
#     "mixed fluorescent and daylight, realistic appearance, visible skin texture, "
#     "denim jacket, long hair tied back, thin chain necklace, average build, straight nose, square face"
# )
# test prompt 5
    test_prompt = (
    "22-year-old Black female captured by convenience store checkout camera, verification-area CCTV still, "
    "single person, no documents, "
    "frontal view, head-on, shoulders squared to camera,"
    "eyes open, neutral expression, "
    "slight sensor noise, minor CCTV motion blur, "
    "unedited photograph, no skin retouching, mixed fluorescent and daylight, realistic appearance, visible skin texture, "
    "denim jacket, long hair tied back, thin chain necklace, average build, straight nose, square face"
)
    # Get API key
    api_key = os.getenv("STABILITY_API_KEY")
    if not api_key:
        print("❌ Error: STABILITY_API_KEY not set in .env")
        return

    # SDXL parameters from research_api.py
    engine_id = os.getenv("STABILITY_ENGINE_ID", "stable-diffusion-xl-1024-v1-0")
    steps = int(os.getenv("SDXL_STEPS", "40"))
    steps = max(10, min(steps, 50))  # Clamp between 10-50
    cfg_scale = float(os.getenv("SDXL_CFG", "4.5"))
    width = int(os.getenv("SDXL_WIDTH", "1024"))
    height = int(os.getenv("SDXL_HEIGHT", "1024"))
    style_preset = os.getenv("SDXL_STYLE_PRESET", "").strip()

    url = f"https://api.stability.ai/v1/generation/{engine_id}/text-to-image"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "image/png",
        "Content-Type": "application/json",
    }

    payload = {
        "cfg_scale": cfg_scale,
        "clip_guidance_preset": "NONE",
        "samples": 1,
        "steps": steps,
        "width": width,
        "height": height,
        "text_prompts": [
            {"text": test_prompt, "weight": 1.0},
            {"text": SDXL_NEGATIVE_PROMPT, "weight": -0.7},
        ],
    }
    
    if style_preset:
        payload["style_preset"] = style_preset

    print(f"📝 Prompt: {test_prompt[:100]}...")
    print(f"\n⚙️  Parameters:")
    print(f"   Steps: {steps}")
    print(f"   CFG Scale: {cfg_scale}")
    print(f"   Resolution: {width}x{height}")
    print(f"   Negative Weight: -0.7")
    print(f"   Style Preset: {style_preset or '(empty)'}")
    print(f"\n⏳ Sending request to Stability AI...")

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=180)
        
        if resp.status_code != 200:
            print(f"\n❌ Error: API returned status {resp.status_code}")
            print(f"Response: {resp.text[:400]}")
            return

        # Load image from response
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        
        print("\n✅ Success! SDXL returned an image")
        print(f"   Image size: {img.size[0]}x{img.size[1]}")
        print(f"   Image mode: {img.mode}")
        
        # Optionally save the test image
        output_path = "test_sdxl_output.png"
        img.save(output_path)
        print(f"   Saved to: {output_path}")

    except Exception as e:
        print(f"\n❌ Error occurred:\n{e}")

if __name__ == "__main__":
    main()

