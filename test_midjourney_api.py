#!/usr/bin/env python3
"""
Test script to generate Midjourney images via research_api.py
"""
import requests
import json
import time

def test_midjourney_generation():
    url = "http://localhost:5001/generate/midjourney"
    
    payload = {
        "ethnicity": "Southeast Asian",
        "gender": "female",
        "count": 3
    }
    
    print("Testing Midjourney image generation...")
    print(f"Request: {json.dumps(payload, indent=2)}")
    print(f"Sending POST to {url}...")
    print("\nNote: Midjourney generation can take several minutes per image...")
    
    try:
        response = requests.post(url, json=payload, timeout=600)  # 10 minute timeout
        response.raise_for_status()
        
        result = response.json()
        print("\n✅ Success!")
        print(f"Model: {result.get('model')}")
        print(f"Results: {len(result.get('results', []))} image(s) generated")
        
        for i, res in enumerate(result.get('results', []), 1):
            print(f"\n  Image {i}:")
            print(f"    Prompt: {res.get('prompt', '')[:100]}...")
            print(f"    Image path: {res.get('image_path', '')}")
            if 'meta' in res:
                meta = res['meta']
                print(f"    Case ID: {meta.get('case_id', 'N/A')}")
                print(f"    Age: {meta.get('age', 'N/A')}")
                print(f"    Ethnicity: {meta.get('ethnicity', 'N/A')}")
                print(f"    Gender: {meta.get('gender', 'N/A')}")
        
        return result
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to API.")
        print("   Make sure research_api.py is running on http://localhost:5001")
        print("   Start it with: python research_api.py")
        return None
    except requests.exceptions.Timeout:
        print("\n❌ Error: Request timed out (Midjourney generation takes a long time)")
        return None
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ HTTP Error: {e}")
        print(f"   Response: {response.text[:500]}")
        return None
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None

if __name__ == "__main__":
    test_midjourney_generation()
