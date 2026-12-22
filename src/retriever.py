"""Load the vectorstore and retrieve chunks (with optional subject filter)."""
import re

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src import config


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY
    )


def load_vectorstore():
    # allow_dangerous_deserialization is safe here because we built the index ourselves
    return FAISS.load_local(
        config.VECTORSTORE_DIR, get_embeddings(), allow_dangerous_deserialization=True
    )


def list_subjects(vs) -> list[str]:
    return sorted(
        {d.metadata["subject"] for d in vs.docstore._dict.values() if d.metadata.get("subject")}
    )


def detect_subject(question: str, subjects: list[str]):
    """Return the subject (e.g. 'DBMS') if its name appears in the question."""
    q = question.lower()
    for s in subjects:
        if re.search(rf"\b{re.escape(s.lower())}\b", q):
            return s
    return None


def retrieve(vs, question: str, subject: str | None = None):
    """Returns (docs, subject_used). Auto-detects the subject if none is given."""
    subject = subject or detect_subject(question, list_subjects(vs))
    if subject:
        docs = vs.similarity_search(
            question, k=config.TOP_K, fetch_k=50, filter={"subject": subject}
        )
    else:
        docs = vs.similarity_search(question, k=config.TOP_K)
    return docs, subject
