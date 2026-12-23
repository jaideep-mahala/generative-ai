"""14 | CrewAI Knowledge

Answer technical questions from a product specification.
A knowledge source contains reference material. A missing specification
should lead to an explicit unknown instead of an invented value.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/14_crewai_knowledge.py
    python 02_crewai/14_crewai_knowledge.py --live

Try it yourself
    Ask about battery life without adding it to the source.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-knowledge/
"""

import os
import sys

SPEC = "Atlas Mini has 16 GB RAM and a 512 GB SSD."


def practice():
    import re

    for field in ["RAM", "SSD", "battery"]:
        match = re.search(r"(\d+ GB) " + field, SPEC)
        print(field, match.group(1) if match else "unknown")


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource

    specification = StringKnowledgeSource(content=SPEC)

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Support specialist",
            "Use the Atlas Mini knowledge source. Report RAM, SSD and battery life. Mark unsupported fields unknown.",
            "Three labeled fields",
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
        agents=agents, tasks=tasks, verbose=True, knowledge_sources=[specification]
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
