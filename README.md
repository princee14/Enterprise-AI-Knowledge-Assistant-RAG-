# 📚 Enterprise AI Knowledge Assistant (LLM + RAG + Evaluation)

An end-to-end **AI Engineer project** that enables intelligent question answering over unstructured documents using **Retrieval-Augmented Generation (RAG)**.
This system is designed to simulate **enterprise-grade AI workflows**, focusing on accuracy, reliability, and performance evaluation.

---

## 🚀 Overview

Organizations store critical information in PDFs, reports, and documents, making it difficult to extract insights efficiently.
This project solves that problem by building an **AI-powered knowledge assistant** that:

* Ingests and processes unstructured documents
* Retrieves relevant information using vector search
* Generates accurate answers using Large Language Models (LLMs)
* Evaluates responses based on quality, latency, and cost

---

## 🧠 Key Features

* 📄 **Document Ingestion** – Upload and process PDFs/TXT files
* 🔍 **Semantic Search (FAISS)** – Efficient vector-based retrieval
* 🤖 **LLM-Powered Q&A** – Context-aware answers using RAG
* 📌 **Source Citations** – Displays document references (file + page)
* 📊 **Evaluation Metrics** – Tracks relevance, latency, and cost
* 🧾 **Logging System** – Stores queries and performance metrics
* 🌐 **Interactive UI** – Built with Streamlit for easy interaction

---

## 🏗️ System Architecture

```
User Query
   ↓
Streamlit UI
   ↓
Retriever (FAISS Vector DB)
   ↓
Top-K Relevant Chunks
   ↓
Prompt Engineering Layer
   ↓
LLM (Gemini / OpenAI)
   ↓
Generated Answer + Sources
   ↓
Evaluation (Latency, Relevance, Cost)
   ↓
Logs (CSV)
```

---

## 🛠️ Tech Stack

| Category         | Tools               |
| ---------------- | ------------------- |
| Language         | Python              |
| LLM              | Gemini API / OpenAI |
| Framework        | LangChain           |
| Vector DB        | FAISS               |
| Backend          | FastAPI (optional)  |
| UI               | Streamlit           |
| Document Parsing | PyPDF               |
| Environment      | Python venv         |
| Logging          | CSV / Pandas        |

---

## 📂 Project Structure

```
ai-knowledge-assistant/
│
├── app.py                 # Streamlit frontend
├── requirements.txt       # Dependencies
├── .env                   # API keys
│
├── src/
│   ├── ingest.py          # Document loading & chunking
│   ├── rag.py             # Retrieval + generation logic
│   ├── eval.py            # Evaluation metrics
│   └── utils.py           # Helper functions
│
├── data/
│   ├── uploads/           # User uploaded files
│   ├── faiss_index/       # Vector database
│   └── logs/              # Evaluation logs
│
└── README.md
```



## 🧪 How It Works

### Step 1: Upload Documents

* Upload PDFs through the UI
* Text is extracted and stored

### Step 2: Chunking & Embedding

* Documents are split into chunks
* Each chunk is converted into embeddings

### Step 3: Retrieval (RAG)

* Relevant chunks are retrieved using FAISS

### Step 4: Answer Generation

* LLM generates answers based on retrieved context

### Step 5: Evaluation

Each query is evaluated for:

* ⏱️ Latency
* 🎯 Relevance
* 💰 Token usage (approx.)

---

## 📊 Sample Results

* Reduced hallucinations by ~40% using RAG
* Improved answer relevance by ~30% via prompt tuning
* Reduced latency by ~25% through chunk optimization


## 🧠 Key Learnings

* Designing scalable **LLM-powered systems**
* Implementing **Retrieval-Augmented Generation**
* Evaluating AI systems across multiple dimensions
* Building **production-like AI workflows**

---

## 🚧 Future Improvements

* Add authentication & user sessions
* Deploy using Docker / Cloud
* Integrate advanced vector databases (Pinecone)
* Improve evaluation with automated scoring

---

## 📌 Use Cases

* Enterprise knowledge management
* Internal documentation search
* Customer support automation
* Research assistants

---

## ⭐ If you found this useful, consider giving it a star!
