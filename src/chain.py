"""Prompt + LLM + RAG answer function."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src import config
from src.retriever import retrieve
from src.utils import format_context

SYSTEM_PROMPT = f"""You are a college assistant. Answer the student's question using ONLY the context below.

Rules:
- If the answer is not clearly present in the context, reply exactly: "{config.NOT_FOUND_MSG}"
- Do not use outside knowledge. Do not guess.
- Reply in English.
- Be concise. Use bullet points for lists such as unit topics.
- Do not invent page numbers; sources are shown separately."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def build_chain():
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL, temperature=0, google_api_key=config.GOOGLE_API_KEY
    )
    return PROMPT | llm | StrOutputParser()


def answer_question(vs, chain, question: str, subject: str | None = None):
    """Returns (answer, docs, subject_used)."""
    docs, used = retrieve(vs, question, subject)
    if not docs:
        return config.NOT_FOUND_MSG, [], used
    answer = chain.invoke({"context": format_context(docs), "question": question})
    return answer, docs, used
