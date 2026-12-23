"""20 | Agentic RAG With LlamaIndex

Route multiplication to a calculator and document questions to an index.
Use a local LlamaIndex keyword index for the optional path. This avoids
hosted embeddings and returns the original supporting text. Follow-up
questions reuse the last document subject in this small session.

Run from the repository root
    python 03_automation/20_agentic_rag_with_llamaindex.py
    python 03_automation/20_agentic_rag_with_llamaindex.py --index

Try it yourself
    Ask about a missing product. Check that no text is invented.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/building-agentic-rag-system-using-llamaindex/
"""

import re
import sys
from pathlib import Path

FOLDER = Path(__file__).with_name("notes")


def build_search():
    if "--index" in sys.argv:
        from llama_index.core import Document, SimpleKeywordTableIndex
        from llama_index.core.llms import MockLLM

        documents = [
            Document(text=path.read_text(encoding="utf-8"))
            for path in FOLDER.glob("*.txt")
        ]
        # Supply a placeholder to prevent automatic provider initialization.
        local_model = MockLLM()
        # The simple retriever extracts keywords without calling an LLM.
        index = SimpleKeywordTableIndex.from_documents(documents, llm=local_model)
        retriever = index.as_retriever(retriever_mode="simple", llm=local_model)
        return lambda term: [hit.node.get_content() for hit in retriever.retrieve(term)]
    texts = [p.read_text(encoding="utf-8") for p in FOLDER.glob("*.txt")]
    return lambda term: [t for t in texts if term.lower() in t.lower()]


def ask(question, search, state):
    product = re.fullmatch(r"(\d+)\s*[*x]\s*(\d+)", question)
    if product:
        a, b = map(int, product.groups())
        return a * b
    subject = question if question != "again" else state.get("subject")
    if not subject:
        return "Specify a subject"
    state["subject"] = subject
    matches = search(subject)
    return matches[0].strip() if matches else "No evidence"


if __name__ == "__main__":
    search = build_search()
    state = {}
    for q in ["atlas", "6 * 7", "again", "unlisted"]:
        print(q, ask(q, search, state))
    assert "512" in ask("atlas", search, state)
