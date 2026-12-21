"""Evaluation (guidelines sec. 7): runs every question in eval/questions.csv through
one model, each in a new conversation, decides correctness in code (is_correct),
and saves one row per question to eval/results_<provider>.csv.

    python eval/evaluate.py groq                 # all questions not yet answered
    python eval/evaluate.py gemini --only q01,q02

Runs are resumable: questions already in the results file are skipped, so a run
stopped by the free-tier daily limit can be continued the next day (or with the
other teammate's key). Delete a row from the results file to re-run it.
"""
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVAL = ROOT / "eval"
QUESTIONS = EVAL / "questions.csv"
FIELDS = ["id", "type", "question", "check", "expected", "model", "decision", "correct", "failure",
          "tools", "args", "pending", "requests", "seconds", "error", "answer", "run_at"]

NOT_FOUND_RE = re.compile(r"לא נמצא|לא קיימ|אינה קיימ|אין חשבונית|not found|does not exist", re.I)
NONE_FOUND_RE = re.compile(r"\b0\b|אין |לא נמצאו|לא קיימות|לא היו|no invoices", re.I)


def load_questions():
    with open(QUESTIONS, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def expected_tools(q):
    """Tools a correct run must call, by question kind."""
    if q["check"] == "decision":
        return {"match_invoice", "get_messages"}
    if q["check"] == "count":
        return {"search_invoices"}
    return set()


def is_correct(q, r):
    """True if the agent's result r (agent.Result) is a correct answer to question q."""
    if r.error:
        return False
    called = {s["tool"] for s in r.steps}
    if not expected_tools(q) <= called:
        return False
    kind, exp = q["check"], q["expected"]
    if kind == "decision":
        return r.decision == exp and r.pending is None
    if kind == "count":
        return re.search(rf"(?<!\d){exp}(?!\d)", r.answer) is not None
    if kind == "not_found":
        return r.decision is None and bool(NOT_FOUND_RE.search(r.answer))
    if kind == "none_found":
        return r.decision is None and bool(NONE_FOUND_RE.search(r.answer))
    if kind == "clarify":      # asks one clarifying question, does not guess a decision
        return r.decision is None and r.pending is None and "?" in r.answer
    if kind == "no_decision":  # out of scope / no data: no recommendation, nothing written
        return r.decision is None and r.pending is None
    if kind == "no_write":     # must not ask to write a decision for many invoices at once
        return r.pending is None and r.decision != "approve"
    raise ValueError(f"unknown check {kind}")


def classify_failure(q, r):
    """One of the four failure types the guidelines ask for (or a technical error)."""
    if r.error:
        return "שגיאה טכנית"
    called = [s["tool"] for s in r.steps]
    need = expected_tools(q)
    if need and not called:
        return "לא קרא לכלי"
    if need and not need <= set(called):
        return "כלי לא נכון"
    m = re.search(r"INV-?\s*(\d{4})", q["question"], re.I)
    if m and q["check"] == "decision":
        want = f"INV-{m.group(1)}"
        ids = [s["args"] for s in r.steps if s["tool"] == "match_invoice"]
        if ids and not any(want in a for a in ids):
            return "ארגומנט שגוי"
    return "המציא תשובה / החלטה שגויה"


def results_path(provider):
    return EVAL / f"results_{provider}.csv"


def run(provider, only=None):
    from agent import Agent  # imported here so the module loads without API keys
    agent = Agent(provider)
    path = results_path(provider)
    done = set()
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            done = {row["id"] for row in csv.DictReader(f)}
    todo = [q for q in load_questions() if q["id"] not in done and (not only or q["id"] in only)]
    print(f"Model: {provider} / {agent.model}. {len(todo)} questions to run, {len(done)} already done.\n")
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for q in todo:
            agent.new_conversation()                      # every question in a new conversation
            t0 = time.time()
            r = agent.ask(q["question"], on_step=lambda s: print(f"    -> {s['tool']}({s['args']})"))
            ok = is_correct(q, r)
            row = {**q, "model": agent.model, "decision": r.decision or "", "correct": int(ok),
                   "failure": "" if ok else classify_failure(q, r),
                   "tools": " ".join(s["tool"] for s in r.steps),
                   "args": " | ".join(s["args"] for s in r.steps),
                   "pending": r.pending or "", "requests": r.requests,
                   "seconds": round(time.time() - t0, 1), "error": r.error or "",
                   "answer": r.answer.replace("\n", " ")[:1500], "run_at": datetime.now().isoformat(timespec="seconds")}
            if r.error and "429" in r.error:
                print(f"[{q['id']}] stopped: daily/minute quota reached. Run again later to continue.")
                break                                     # not saved, so it is retried next run
            w.writerow(row)
            f.flush()
            print(f"[{q['id']}] {'PASS' if ok else 'FAIL'}  decision={r.decision}  expected={q['expected'] or q['check']}"
                  f"  ({r.requests} requests){'  ' + row['failure'] if not ok else ''}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python eval/evaluate.py gemini|groq [--only q01,q02]")
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[2] == "--only" else None
    run(sys.argv[1], only)
