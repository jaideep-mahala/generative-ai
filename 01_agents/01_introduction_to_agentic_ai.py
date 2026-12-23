"""01 | Introduction To Agentic AI

Observe a queue, choose a scaling action and check the result.
The queue is simulated. A rule stands in for the policy an LLM could choose.
The step limit stops the agent even if new work arrives faster than it can drain.

Run from the repository root
    python 01_agents/01_introduction_to_agentic_ai.py

Try it yourself
    Set incoming to 25. Why does the agent stop with work left?

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/what-is-agentic-ai/
"""


def drain(backlog, incoming, limit=6):
    workers = 1
    for step in range(limit):
        if backlog <= 0:
            break
        # One worker processes five jobs per tick. Capacity is capped.
        if backlog > workers * 5:
            workers = min(4, workers + 1)
        backlog = max(0, backlog + incoming - workers * 5)
        print(step + 1, "workers", workers, "remaining", backlog)
    return backlog


if __name__ == "__main__":
    assert drain(34, 4) == 0
    assert drain(10, 25, 2) > 0
