import os

def llm_answer(question: str, evidence_text: str, provider: str = "Gemini") -> str:
    """
    Optional LLM answer. If LLM fails (quota/rate limit/etc), raise RuntimeError.
    app.py will catch and fallback to Offline without showing ugly error.
    """
    provider = (provider or "").strip().lower()

    if provider == "gemini":
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("LLM not configured")

        genai.configure(api_key=api_key)

        # Use a model you have
        model = genai.GenerativeModel("models/gemini-2.0-flash")

        prompt = f"""
Answer using ONLY the evidence. If not found, say: "I don’t have enough information in the uploaded documents."

QUESTION:
{question}

EVIDENCE:
{evidence_text}

Return:
1) Short answer (1-2 lines)
2) Bullet points (if helpful)
3) Citations like: [source | chunk_id]
"""

        try:
            resp = model.generate_content(prompt)
            return resp.text.strip()
        except Exception:
            # IMPORTANT: do not leak provider error to user UI
            raise RuntimeError("LLM unavailable")

    raise RuntimeError("LLM provider not configured")
