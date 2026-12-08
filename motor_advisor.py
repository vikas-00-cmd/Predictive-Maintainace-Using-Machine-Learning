"""Motor Maintenance Advisor using Groq multimodal (qwen/qwen3.8-27b)."""

import base64
import io
import json
import os
import sys
from PIL import Image
from groq import Groq
import streamlit as st

api_key = st.secrets["MY_API_KEY"]
client = Groq(api_key=api_key)

PROMPT = """You are a motor maintenance expert. Analyze the motor image (if provided) and prediction data below.
Provide:
1. What this motor condition/fault means in simple terms
2. Urgency level (Low / Medium / High / Critical)
3. Immediate actions to take
4. Recommended maintenance schedule
5. Preventive measures for the future

Prediction Data:
{json_data}"""


def main():
    if not os.path.exists("ml_model.json"):
        print("Run predict_cli.py first to generate ml_model.json")
        return

    with open("ml_model.json") as f:
        prediction = json.load(f)

    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    content_parts = [{"type": "text", "text": PROMPT.format(json_data=json.dumps(prediction, indent=2))}]

    if image_path and os.path.exists(image_path):
        img = Image.open(image_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        print(f"Analyzing motor image: {image_path}")
    elif image_path:
        print(f"Image not found: {image_path}")
    else:
        print("No image provided - text only analysis")

    print("Getting AI recommendations...")
    try:
        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": content_parts}],
            reasoning_effort="none",
        )
        print("\n" + "=" * 55)
        print("MOTOR MAINTENANCE ADVISOR REPORT")
        print("=" * 55)
        print(response.choices[0].message.content)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
