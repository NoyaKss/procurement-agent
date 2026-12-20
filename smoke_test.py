"""First tool-calling test (guidelines sec. 4 + 7): runs 5 questions with a known
answer through one model and prints c/R. Uses the same agent as the app (agent.py).

    python smoke_test.py gemini
    python smoke_test.py groq

A case passes when the required tools were called AND the agent's final
"החלטה: ..." line equals the expected decision (or, for the count question,
the right number appears in the answer).
"""
import sys

from agent import Agent

# (question, tools that must be called, expected decision or None, text that must appear or None)
CASES = [
    ("מה הסטטוס של חשבונית INV-9055, ומה את ממליצה לעשות איתה?", {"match_invoice", "get_messages"}, "approve", None),
    ("האם לאשר את חשבונית INV-9024?", {"match_invoice", "get_messages"}, "hold", None),
    ("כמה חשבוניות חסומות יש לספק S02?", {"search_invoices"}, None, "10"),
    ("בדקי את חשבונית INV-9011. יש בה בעיה?", {"match_invoice"}, "reject", None),
    ("מה לעשות עם חשבונית INV-9807?", {"match_invoice"}, "reject", None),
]


def main():
    provider = sys.argv[1] if len(sys.argv) > 1 else "gemini"
    try:
        agent = Agent(provider)
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))
    print(f"Model: {provider} / {agent.model}\n")
    correct = requests = 0
    for i, (q, need, decision, text) in enumerate(CASES, 1):
        print(f"[{i}] {q}")
        agent.new_conversation()                       # every question in a new conversation
        r = agent.ask(q, on_step=lambda s: print(f"    -> {s['tool']}({s['args']})"))
        requests += r.requests
        called = {s["tool"] for s in r.steps}
        if r.error:
            ok = False
            print(f"    error: {r.error}")
            if r.detail:
                print(f"    detail: {r.detail}")
        else:
            ok = need <= called and (r.decision == decision if decision else text in r.answer)
            print(f"    answer: {r.answer[:400]}")
            print(f"    decision: {r.decision}  (expected: {decision or text})")
        correct += ok
        print(f"    {'PASS' if ok else 'FAIL'}\n")
    print(f"c/R = {correct}/{len(CASES)}  for {agent.model}  ({requests} requests)")


if __name__ == "__main__":
    main()
