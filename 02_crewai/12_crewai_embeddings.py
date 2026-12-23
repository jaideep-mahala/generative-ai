"""12 | CrewAI Embeddings

Rank AI history notes by cosine similarity.
Local word counts reveal the math. Live mode configures an OpenAI embedder
for CrewAI memory so semantically similar text can also be retrieved.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/12_crewai_embeddings.py
    python 02_crewai/12_crewai_embeddings.py --live

Try it yourself
    Replace transformer with attention and inspect the ranking.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-embeddings/
"""

import os
import sys
from collections import Counter
from math import sqrt


def similarity(a, b):
    left, right = Counter(a.lower().split()), Counter(b.lower().split())
    dot = sum(count * right[word] for word, count in left.items())
    norm = lambda v: sqrt(sum(n * n for n in v.values()))
    denominator = norm(left) * norm(right)
    return dot / denominator if denominator else 0.0


def practice():
    notes = ["1956 Dartmouth workshop", "2017 transformer architecture", "2012 AlexNet"]
    scores = sorted(
        ((similarity("transformer history", n), n) for n in notes), reverse=True
    )
    print(scores)
    assert scores[0][1].startswith("2017")


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Historian",
            "Compare the 1956 Dartmouth workshop and the 2017 Transformer paper.",
            "Two dated facts",
        ),
        (
            "Writer",
            "Explain the relationship between those milestones.",
            "Short timeline",
        ),
    ]
    for role, objective, output in jobs:
        worker = Agent(
            role=role,
            goal=objective,
            backstory=f"You are the team's {role}. Explain assumptions and flag missing inputs.",
            llm=model,
        )
        agents.append(worker)
        # Forward previous results as context so the final role can synthesize them.
        tasks.append(
            Task(
                description=objective,
                expected_output=output,
                agent=worker,
                context=tasks.copy(),
            )
        )
    return Crew(
        agents=agents,
        tasks=tasks,
        verbose=True,
        memory=True,
        embedder={
            "provider": "openai",
            "config": {"model_name": "text-embedding-3-small"},
        },
    )


if __name__ == "__main__":
    if "--live" in sys.argv:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit(
                "Set OPENAI_API_KEY for live mode. Omit --live for local practice."
            )
        print(build_crew().kickoff())
    else:
        print("Local exercise using Python rules")
        practice()
