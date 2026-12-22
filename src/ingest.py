"""Load PDFs -> split -> embed -> save FAISS index.

Run from the project root:  python -m src.ingest
File naming: SUBJECT_anything.pdf (e.g. DBMS_syllabus.pdf) -> subject metadata = DBMS
"""
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.retriever import get_embeddings
from src.utils import subject_from_filename

BATCH_SIZE = 50        # avoids free-tier rate limits
SLEEP_SECONDS = 1.5


def load_pdfs():
    pdf_files = sorted(Path(config.DATA_DIR).glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in '{config.DATA_DIR}/'. Add your PDFs first.")

    docs = []
    for pdf in pdf_files:
        pages = PyPDFLoader(str(pdf)).load()
        kept = 0
        for p in pages:
            if not p.page_content.strip():
                continue  # skip empty pages
            p.metadata["source"] = pdf.name
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1  # 1-based page number
            p.metadata["subject"] = subject_from_filename(pdf.name)
            docs.append(p)
            kept += 1
        print(f"  {pdf.name}: text found on {kept}/{len(pages)} pages")
        if kept == 0:
            print(f"  WARNING: {pdf.name} looks scanned (no text extracted). It needs OCR.")
    return docs


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def build_index(chunks):
    emb = get_embeddings()
    vs = None
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        if vs is None:
            vs = FAISS.from_documents(batch, emb)
        else:
            vs.add_documents(batch)
        print(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")
        time.sleep(SLEEP_SECONDS)
    return vs


def main():
    if not config.GOOGLE_API_KEY:
        raise SystemExit("GOOGLE_API_KEY not found. Check your .env file.")
    print("Loading PDFs...")
    docs = load_pdfs()
    chunks = split_docs(docs)
    print(f"Total chunks: {len(chunks)}")
    print("Embedding and indexing...")
    vs = build_index(chunks)
    vs.save_local(config.VECTORSTORE_DIR)
    print(f"Done. Index saved to '{config.VECTORSTORE_DIR}/'.")


if __name__ == "__main__":
    main()
