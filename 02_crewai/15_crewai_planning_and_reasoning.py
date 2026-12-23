"""15 | CrewAI Planning And Reasoning

Build a three-day workshop with prerequisite checks.
Run live twice, adding --basic the second time to disable crew planning
and agent reasoning. Compare how well the schedules respect dependencies.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/15_crewai_planning_and_reasoning.py
    python 02_crewai/15_crewai_planning_and_reasoning.py --live

Try it yourself
    Swap retrieval and evaluation to trigger a prerequisite warning.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-planning-and-reasoning/
"""

import os
import sys


def practice():
    sessions = [
        ("Embeddings", None),
        ("Retrieval", "Embeddings"),
        ("Evaluation", "Retrieval"),
    ]
    done = set()
    for day, (topic, required) in enumerate(sessions, 1):
        if required and required not in done:
            print("Missing prerequisite", required)
            break
        print(day, topic)
        done.add(topic)


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    advanced = "--basic" not in sys.argv

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Instructor",
            "Design a three-day RAG workshop covering embeddings, retrieval and evaluation. Check each prerequisite.",
            "One lab, instructor role and prerequisite per day",
        ),
    ]
    for role, objective, output in jobs:
        worker = Agent(
            role=role,
            goal=objective,
            backstory=f"You are the team's {role}. Explain assumptions and flag missing inputs.",
            llm=model,
            reasoning=advanced,
            max_reasoning_attempts=2,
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
        agents=agents, tasks=tasks, verbose=True, planning=advanced, planning_llm=model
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
