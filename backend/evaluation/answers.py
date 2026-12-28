"""End-to-end evaluation with the configured LLM.  python -m evaluation.answers

questions.json was used while building; holdout.json was written after the last change.

Automatic checks per question: correct (expected figures present / abstained when it should),
citation (a cited source is from an expected section), grounded (no figure missing from sources).
Read the saved answers too: string checks cannot judge wording."""
import json
import re
import sys
import time
from pathlib import Path

from app import config
from app.assistant import Assistant, unsupported_numbers
from app.retriever import load_retriever

from .retrieval import QUESTIONS


def matches(text: str, options: str) -> bool:
    return any(re.search(rf"(?<![\d.,]){re.escape(o)}(?!\d)", text, re.I) for o in options.split("|"))


def judge(item: dict, a) -> dict:
    if "doc" not in item:
        ok = a.status == "not_found"
        return {"correct": ok, "citation": ok, "grounded": ok}
    cited = any(s["document"] == item["doc"] and any(x in s["section"] + ":" for x in item["sections"]) for s in a.sources)
    evidence = " ".join(s["excerpt"] for s in a.sources) + item["q"]
    return {"correct": a.status != "not_found" and all(matches(a.text, m) for m in item["must"]),
            "citation": cited, "grounded": not unsupported_numbers(a.text, evidence)}


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    folder = Path(__file__).parent
    holdout = json.loads((folder / "holdout.json").read_text(encoding="utf-8"))
    assistant, rows = Assistant(load_retriever()), []
    for item in QUESTIONS + holdout:
        t = time.perf_counter()
        a = assistant.ask(item["q"])
        row = {"question": item["q"], "type": item["type"], **judge(item, a), "status": a.status,
               "seconds": round(time.perf_counter() - t, 1), "answer": a.text,
               "sources": [f"{s['document']} p{s['page']} {s['section']}" for s in a.sources]}
        rows.append(row)
        print(f"{'ok ' if row['correct'] else 'BAD'} cite={row['citation']:d} grd={row['grounded']:d} {row['status']:9} {row['seconds']:5}s {item['q']}\n      {a.text[:260]!r}")
    summary = {"model": config.LLM_MODEL}
    for name, part in (("development", rows[:len(QUESTIONS)]), ("holdout", rows[len(QUESTIONS):])):
        summary[name] = {k: f"{sum(r[k] for r in part)}/{len(part)}" for k in ("correct", "citation", "grounded")}
    summary["median_seconds"] = sorted(r["seconds"] for r in rows)[len(rows) // 2]
    print(summary)
    (folder / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
