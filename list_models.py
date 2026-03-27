import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found in .env")

genai.configure(api_key=api_key)

print("AVAILABLE MODELS + SUPPORTED METHODS\n")
for m in genai.list_models():
    print(f"{m.name} -> {m.supported_generation_methods}")
