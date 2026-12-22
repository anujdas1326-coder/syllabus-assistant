"""Streamlit UI.  Run: streamlit run app.py"""
import os

import streamlit as st

# Read the key from Streamlit Cloud / HF Spaces secrets (locally, .env is used)
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

from src import config  # noqa: E402,F401  (import after secrets are set)
from src.chain import answer_question, build_chain  # noqa: E402
from src.retriever import list_subjects, load_vectorstore  # noqa: E402
from src.utils import format_sources, is_not_found  # noqa: E402

st.set_page_config(page_title="Syllabus Assistant", page_icon="🎓")
st.title("🎓 College Syllabus Assistant")
st.caption("Answers from your syllabus and rules PDFs, with page numbers.")


@st.cache_resource
def init():
    vs = load_vectorstore()
    return vs, build_chain(), list_subjects(vs)


try:
    vs, chain, subjects = init()
except Exception as e:
    st.error(
        "Could not load the vectorstore. Run `python -m src.ingest` first "
        f"and check your GOOGLE_API_KEY.\n\nError: {e}"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Subject filter", ["Auto-detect"] + subjects)
    subject = None if choice == "Auto-detect" else choice
    st.caption("Auto-detect: if your question names a subject (e.g. DBMS), only that subject is searched.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write("•", s)

if question := st.chat_input("Ask a question (e.g. What topics are in DBMS unit 3?)"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                answer, docs, used = answer_question(vs, chain, question, subject)
            except Exception as e:
                answer, docs, used = f"An error occurred: {e}", [], None
        st.markdown(answer)
        sources = [] if is_not_found(answer) else format_sources(docs)
        if used:
            st.caption(f"Subject filter: {used}")
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.write("•", s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
