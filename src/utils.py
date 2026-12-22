"""Small helpers: subject, context and source formatting."""
from pathlib import Path

from src import config


def subject_from_filename(filename: str) -> str:
    """DBMS_syllabus.pdf -> DBMS, exam_rules.pdf -> EXAM"""
    return Path(filename).stem.split("_")[0].upper()


def format_context(docs) -> str:
    """Build the context passed to the LLM, with a source label on each chunk."""
    parts = []
    for d in docs:
        label = f"[{d.metadata.get('source')}, page {d.metadata.get('page')}]"
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def format_sources(docs) -> list[str]:
    """Unique, sorted 'file, page N' list."""
    seen = {(d.metadata.get("source"), d.metadata.get("page")) for d in docs}
    return [f"{src}, page {pg}" for src, pg in sorted(seen, key=lambda x: (str(x[0]), x[1] or 0))]


def is_not_found(answer: str) -> bool:
    return answer.strip().lower().startswith(config.NOT_FOUND_MSG[:20].lower())
