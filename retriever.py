import re
from typing import List, Dict, Tuple
from collections import Counter

import faiss
from sentence_transformers import SentenceTransformer

# Local embeddings (no quota)
_EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

STOPWORDS = set("""
a an and are as at be been but by can could did do does doing for from had has have having he her hers him his
i if in into is it its me my of on or our ours she should so than that the their them they this to was we were
what when where which who why will with you your yours candidate document pdf file mentioned
""".split())

YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
EMAIL_PATTERN = re.compile(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
NAME_LINE_PATTERN = re.compile(r"^[A-Z][A-Z\s]{4,40}$")  # PRINCE GUPTA
BAD_HEADERS = {"education", "experience", "skills", "projects", "certifications", "coursework", "internships", "micro internships"}


def retrieve_top_k(query: str, index: faiss.Index, metadata: List[Dict], top_k: int = 5) -> List[Dict]:
    q_vec = _EMBED_MODEL.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, top_k)

    results = []
    for rank, i in enumerate(idxs[0]):
        if i == -1:
            continue
        item = metadata[i].copy()
        item["score"] = float(scores[0][rank])
        results.append(item)
    return results


def _split_sentences(text: str) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 25]


def _tokenize(s: str) -> List[str]:
    words = re.findall(r"[A-Za-z]{3,}", s.lower())
    return [w for w in words if w not in STOPWORDS]


def _overlap_score(sentence: str, query: str) -> int:
    q = set(_tokenize(query))
    s = set(_tokenize(sentence))
    return len(q & s)


def citations_only(contexts: List[Dict]) -> str:
    seen = set()
    lines = []
    for c in contexts:
        key = (c.get("source"), c.get("chunk_id"))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{c.get('source')} | chunk {c.get('chunk_id')}]")
    return "\n".join(lines)


def format_evidence(contexts: List[Dict], max_chars: int = 380) -> str:
    out = ""
    for c in contexts:
        txt = (c.get("text", "") or "").replace("\n", " ")
        snippet = txt[:max_chars] + ("..." if len(txt) > max_chars else "")
        out += f"**[{c.get('source')} | chunk {c.get('chunk_id')}]**\n{snippet}\n\n"
    return out


def _extract_name_best_effort(contexts: List[Dict]) -> str:
    """
    Stronger name extractor:
    1) Prefer chunk_id 0 (often header)
    2) Prefer ALL-CAPS 2-4 word line
    3) Avoid section headers like "Micro Internships"
    4) If email exists, try line above email line
    """
    # sort: chunk_id==0 first, then score desc
    ordered = sorted(
        contexts,
        key=lambda c: (c.get("chunk_id", 999) != 0, -float(c.get("score", 0)))
    )

    for c in ordered[:3]:
        lines = (c.get("text", "") or "").splitlines()[:40]

        # Pass A: ALL-CAPS likely name
        for line in lines:
            raw = line.strip()
            if not raw:
                continue
            clean = re.sub(r"[^A-Za-z\s]", "", raw).strip()
            low = clean.lower()
            words = clean.split()

            if low in BAD_HEADERS:
                continue

            if NAME_LINE_PATTERN.match(raw) and 2 <= len(words) <= 4:
                # reject obvious headers
                if any(h in low for h in BAD_HEADERS):
                    continue
                return clean.title()

        # Pass B: email line → try previous non-empty line as name
        for i, line in enumerate(lines):
            if EMAIL_PATTERN.search(line):
                # scan upward for a plausible name line
                for j in range(i - 1, max(i - 8, -1), -1):
                    cand = lines[j].strip()
                    cand_clean = re.sub(r"[^A-Za-z\s]", "", cand).strip()
                    low = cand_clean.lower()
                    words = cand_clean.split()
                    if not cand_clean or low in BAD_HEADERS:
                        continue
                    if 2 <= len(words) <= 4 and all(w.isalpha() for w in words):
                        if any(h in low for h in BAD_HEADERS):
                            continue
                        return cand_clean.title()

    return ""


def offline_answer(query: str, contexts: List[Dict]) -> str:
    """
    Offline: always produce a direct answer + key points + citations.
    """
    q = query.lower().strip()
    if not contexts:
        return "I couldn’t find relevant information in the uploaded documents."

    # NAME / CANDIDATE
    if any(x in q for x in ["full name", "candidate name", "who is the candidate", "name of the candidate", "author", "who wrote"]):
        name = _extract_name_best_effort(contexts)
        if name:
            return f"**Answer:** {name}\n\n**Citations:**\n{citations_only(contexts)}"

    # YEAR / WHEN
    if "year" in q or "when" in q or "date" in q:
        combined = "\n".join([c.get("text", "") or "" for c in contexts])
        years = YEAR_PATTERN.findall(combined)
        if years:
            year = Counter(years).most_common(1)[0][0]
            return f"**Answer:** {year}\n\n**Citations:**\n{citations_only(contexts)}"

    # GENERAL: best matching sentences
    candidates: List[Tuple[int, str, str, int]] = []
    for c in contexts[:5]:
        for sent in _split_sentences(c.get("text", "") or ""):
            sc = _overlap_score(sent, query)
            if sc > 0:
                candidates.append((sc, sent, c.get("source", ""), int(c.get("chunk_id", -1))))

    candidates.sort(key=lambda x: x[0], reverse=True)

    if candidates:
        best = candidates[0][1]
        key_points = []
        cite_lines = []
        used = set()
        for sc, sent, src, cid in candidates[:12]:
            if sent.lower() in used:
                continue
            used.add(sent.lower())
            key_points.append(sent)
            cite_lines.append(f"- [{src} | chunk {cid}]")
            if len(key_points) >= 3:
                break

        bullets = "\n".join([f"- {s}" for s in key_points])
        return f"**Answer:** {best}\n\n**Key points:**\n{bullets}\n\n**Citations:**\n" + "\n".join(cite_lines)

    # fallback excerpt
    excerpt = (contexts[0].get("text", "") or "").replace("\n", " ")[:220]
    return f"**Answer:** {excerpt}...\n\n**Citations:**\n{citations_only(contexts)}"
