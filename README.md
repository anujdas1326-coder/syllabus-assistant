# 🎓 College Syllabus Assistant (RAG)

Ask questions about your college syllabus and rules PDFs and get answers **with file name + page number**.
If the answer isn't in the documents, the bot says so instead of guessing.

**Stack:** LangChain · Gemini (LLM + embeddings) · FAISS · Streamlit

## How it works
```
PDFs -> PyPDFLoader -> RecursiveCharacterTextSplitter (800/150)
     -> Gemini embeddings -> FAISS index (metadata: source, page, subject)

Question -> (auto-detect subject) -> top-4 chunks -> Gemini (context-only prompt) -> answer + sources
```
- **Subject metadata:** file name `DBMS_syllabus.pdf` -> subject `DBMS`; asking "DBMS unit 3?" searches only DBMS chunks.
- **Hallucination control:** strict prompt + fixed fallback message + temperature 0.
- **Citations:** every answer lists `file, page N`.

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env           # then add GOOGLE_API_KEY (free from Google AI Studio)
```
Put PDFs in `data/` named `SUBJECT_something.pdf`, then:
```bash
python -m src.ingest           # build the index
streamlit run app.py           # run the app
python -m eval.run_eval        # evaluate (edit eval/questions.json first)
```

## Evaluation
| Metric | Result |
|---|---|
| Answer accuracy | _fill in after running_ |
| Retrieval hit rate | _fill in_ |
| Correct "I don't know" | _fill in_ |

## What failed / what I learned
_Write your real failures here (e.g. text from tables came out broken; changing chunk size from 500 to 800 moved accuracy from X% to Y%)._

## Limitations
- Scanned PDFs need OCR (not supported).
- Tables in PDFs may extract poorly.
- No chat memory (each question is independent).

## Deploy (free)
Streamlit Community Cloud or Hugging Face Spaces: push the repo (commit the `vectorstore/` folder or run ingest at startup) and add `GOOGLE_API_KEY` in Secrets.
