"""19 | Agentic RAG

Retrieve a runbook, test evidence and retry once with expanded vocabulary.
The controller makes a second search only after a miss. The answer quotes
the matching record with its ID and abstains if both attempts fail.

Run from the repository root
    python 03_automation/19_agentic_rag.py

Try it yourself
    Add a synonym for latency and a corresponding document.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/what-is-agentic-rag/
"""

import re

DOCS = {
    "RB1": "Database timeout: inspect connection pool usage.",
    "RB2": "Memory pressure: inspect the largest process.",
}


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def answer(question):
    terms = tokens(question) - {"what", "should", "i", "do", "the", "a", "is"}
    for attempt in range(2):
        scores = {key: len(tokens(note) & terms) for key, note in DOCS.items()}
        best = max(scores, key=scores.get)
        print("Search", attempt + 1, sorted(terms), scores)
        if scores[best] > 0:
            return f"[{best}] {DOCS[best]}"
        synonyms = {"ram": "memory", "db": "database"}
        terms = {synonyms.get(word, word) for word in terms}
    return "No supporting runbook"


if __name__ == "__main__":
    for query in ["timeout", "RAM", "billing"]:
        print(answer(query))
    assert answer("billing") == "No supporting runbook"
