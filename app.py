import os
import streamlit as st
from dotenv import load_dotenv

from src.ingest import ingest_pdfs
from src.vectorstore import build_faiss_index, load_faiss_index
from src.retriever import retrieve_top_k, offline_answer, format_evidence

# Optional LLM (only used in Hybrid/LLM-only)
try:
    from src.llm_provider import llm_answer
    LLM_PROVIDER_AVAILABLE = True
except Exception:
    LLM_PROVIDER_AVAILABLE = False

# -----------------------------
# ENV / PATHS
# -----------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

UPLOAD_DIR = "data/uploads"
INDEX_DIR = "data/faiss_index"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# -----------------------------
# PAGE
# -----------------------------
st.set_page_config(page_title="Enterprise AI Knowledge Assistant", layout="wide")
st.title("🏢 Enterprise AI Knowledge Assistant")
st.caption("General PDF RAG: local embeddings + FAISS + evidence-first answers (AI Engineer style).")

# -----------------------------
# SIDEBAR: UPLOAD
# -----------------------------
st.sidebar.header("📄 Document Center")
uploaded_files = st.sidebar.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    for f in uploaded_files:
        path = os.path.join(UPLOAD_DIR, f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
    st.sidebar.success("Uploaded!")

# -----------------------------
# SIDEBAR: FILE LIST + DELETE
# -----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("📚 Uploaded Files")

pdfs = sorted([f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")])

if not pdfs:
    st.sidebar.caption("No PDFs uploaded yet.")
else:
    for f in pdfs:
        c1, c2 = st.sidebar.columns([5, 1])
        c1.write(f)
        if c2.button("✖", key=f"delete_{f}"):
            try:
                os.remove(os.path.join(UPLOAD_DIR, f))
            except Exception:
                pass
            st.sidebar.success("Deleted.")
            st.experimental_rerun()


# -----------------------------
# SIDEBAR: ANSWER MODE
# -----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Answer Mode")

mode = st.sidebar.radio(
    "Choose how you want answers:",
    ["Offline Answer (No LLM)", "Hybrid (Try LLM → Fallback)", "LLM Only (LLM required)"],
    index=0,
)

with st.sidebar.expander("⚙️ LLM Settings (optional)"):
    llm_provider = st.selectbox("LLM Provider", ["Gemini"], index=0)
    st.caption("Add GEMINI_API_KEY in .env to use Gemini. If quota is blocked, Hybrid falls back to Offline.")

if GEMINI_API_KEY:
    st.sidebar.success("✅ Gemini API key detected")
else:
    st.sidebar.info("ℹ️ No Gemini key detected (Offline still works)")

st.sidebar.caption("(Those need a live LLM — which you can add later as a hybrid mode.)")

# -----------------------------
# BUILD / REBUILD INDEX BUTTON
# -----------------------------
st.sidebar.markdown("---")
if st.sidebar.button("🔧 Build / Rebuild Index"):
    if not pdfs:
        st.sidebar.error("Upload at least one PDF first.")
    else:
        with st.spinner("Ingesting PDFs → chunking → building FAISS index..."):
            chunks = ingest_pdfs(UPLOAD_DIR)
            build_faiss_index(chunks, INDEX_DIR)
        st.sidebar.success("✅ Index built successfully!")
        st.experimental_rerun()


# -----------------------------
# LOAD INDEX (safe)
# -----------------------------
index = None
metadata = None
try:
    index, metadata = load_faiss_index(INDEX_DIR)
    index_ready = True
except Exception:
    index_ready = False

# -----------------------------
# MAIN: DOCUMENT LIBRARY
# -----------------------------
st.markdown("## 📂 Document Library")
if not pdfs:
    st.info("Upload PDFs from the sidebar to start.")
else:
    for f in pdfs:
        with st.expander(f"📄 {f}"):
            st.write("Uploaded and ready. Build/Rebuild index after changes.")

st.markdown("---")

# -----------------------------
# MAIN: ASK QUESTION
# -----------------------------
st.markdown("## ❓ Ask a Question")
question = st.text_input("Ask anything about the uploaded documents:", placeholder="e.g., What is the main topic of this document?")
top_k = st.slider("Retrieve top-k chunks", 3, 10, 5)
ask = st.button("Ask")

if ask:
    if not question.strip():
        st.warning("Please type a question.")
    elif not index_ready:
        st.error("Index not found. Click **Build / Rebuild Index** in the sidebar first.")
    else:
        with st.spinner("Retrieving relevant passages..."):
            contexts = retrieve_top_k(question, index, metadata, top_k=top_k)

        # Build evidence_text for LLM mode (if used)
        evidence_text = "\n\n".join(
            [f"[{c.get('source')} | chunk {c.get('chunk_id')}]\n{c.get('text')}" for c in contexts]
        )

        tab1, tab2 = st.tabs(["✅ Answer", "📌 Evidence"])

        with tab1:
            # OFFLINE
            if mode == "Offline Answer (No LLM)":
                st.info("📌 Offline mode (no LLM) — direct answer + key points + citations.")
                st.markdown(offline_answer(question, contexts))

            # LLM ONLY
            elif mode == "LLM Only (LLM required)":
                if not LLM_PROVIDER_AVAILABLE:
                    st.error("LLM provider file missing. Create src/llm_provider.py")
                elif not GEMINI_API_KEY:
                    st.error("LLM Only selected, but GEMINI_API_KEY is missing in .env")
                else:
                    try:
                        out = llm_answer(question, evidence_text, provider=llm_provider)
                        st.write(out)
                        st.caption("✅ Answer generated with LLM.")
                    except Exception as e:
                        st.error("LLM is currently unavailable (quota/rate limit). Please use Offline or Hybrid mode.")


            # HYBRID
            else:
                if LLM_PROVIDER_AVAILABLE and GEMINI_API_KEY:
                    try:
                        out = llm_answer(question, evidence_text, provider=llm_provider)
                        st.write(out)
                        st.caption("✅ Answer generated with LLM.")
                    except Exception:
                        st.warning("⚠️ LLM unavailable → falling back to Offline answer.")
                        st.markdown(offline_answer(question, contexts))
                else:
                    st.warning("⚠️ LLM not configured → using Offline answer.")
                    st.markdown(offline_answer(question, contexts))

        with tab2:
            st.markdown("### Retrieved Evidence (Ground Truth)")
            st.markdown(format_evidence(contexts))
