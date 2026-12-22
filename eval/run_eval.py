"""Run the test set and compute accuracy.   Run: python -m eval.run_eval

Edit questions.json to match YOUR PDFs (about 15 questions: ~12 answerable + ~3 unanswerable).
Fields:
  keywords        : words that must all appear in the answer (case-insensitive)
  expected_source : the correct PDF file name (null if answerable is false)
  expected_page   : the correct page number (can be null)
  answerable      : false = the answer is NOT in the PDFs; the bot should say it doesn't know
"""
import json
import time
from pathlib import Path

from src.chain import answer_question, build_chain
from src.retriever import load_vectorstore
from src.utils import is_not_found

SLEEP = 2  # avoids rate limits


def main():
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    vs, chain = load_vectorstore(), build_chain()

    results, ans_ok, hit_ok, abst_ok = [], 0, 0, 0
    n_answerable = sum(q["answerable"] for q in questions)
    n_unans = len(questions) - n_answerable

    for i, q in enumerate(questions, 1):
        answer, docs, _ = answer_question(vs, chain, q["question"])
        row = {"question": q["question"], "answer": answer}

        if q["answerable"]:
            kw_pass = all(k.lower() in answer.lower() for k in q["keywords"]) and not is_not_found(answer)
            hit = any(
                d.metadata.get("source") == q["expected_source"]
                and (q["expected_page"] is None or d.metadata.get("page") == q["expected_page"])
                for d in docs
            )
            ans_ok += kw_pass
            hit_ok += hit
            row.update(answer_correct=kw_pass, retrieval_hit=hit)
        else:
            ok = is_not_found(answer)
            abst_ok += ok
            row.update(abstained_correctly=ok)

        results.append(row)
        print(f"[{i}/{len(questions)}] {q['question']}\n    -> {row}\n")
        time.sleep(SLEEP)

    print("=" * 50)
    if n_answerable:
        print(f"Answer accuracy    : {ans_ok}/{n_answerable} = {ans_ok / n_answerable:.0%}")
        print(f"Retrieval hit rate : {hit_ok}/{n_answerable} = {hit_ok / n_answerable:.0%}")
    if n_unans:
        print(f"Correct 'I don't know': {abst_ok}/{n_unans} = {abst_ok / n_unans:.0%}")
    Path("eval/results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
