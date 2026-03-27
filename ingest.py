import os
from typing import List, Dict
from pypdf import PdfReader


def ingest_pdfs(upload_dir: str) -> List[Dict]:
    """
    Reads all PDFs from upload_dir and returns text chunks
    with metadata for vector indexing.
    """

    documents = []

    for filename in os.listdir(upload_dir):
        if not filename.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(upload_dir, filename)
        reader = PdfReader(file_path)

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text:
                continue

            # Simple chunking (safe + reliable)
            chunk_size = 800
            overlap = 100

            start = 0
            chunk_id = 0

            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end].strip()

                if chunk_text:
                    documents.append({
                        "text": chunk_text,
                        "source": filename,
                        "page": page_num + 1,
                        "chunk_id": chunk_id,
                    })

                start = end - overlap
                chunk_id += 1

    return documents
