"""11 | Memory In CrewAI

Carry a story detail across drafting, editing and publishing.
Task context passes a draft immediately. Crew memory can recall information
on later runs using its configured storage and embedding provider.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/11_memory_in_crewai.py
    python 02_crewai/11_memory_in_crewai.py --live

Try it yourself
    Change the setting in the draft and inspect the consistency check.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/memory-in-crewai/
"""

import os
import sys


def practice():
    memory = {"hero": "Mira", "setting": "Jaipur"}
    draft = f"{memory['hero']} found a clock in {memory['setting']}."
    edited = draft.replace("found", "repaired")
    consistent = all(value in edited for value in memory.values())
    print("Draft:", draft, "Final:", edited if consistent else "Needs revision")


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Author",
            "Write a story about Mira repairing a clock in Jaipur.",
            "Three sentences",
        ),
        (
            "Editor",
            "Make the action more vivid while preserving names and places.",
            "Revised story",
        ),
        (
            "Publisher",
            "Check continuity and provide a title with the edited story.",
            "Titled story",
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
    return Crew(agents=agents, tasks=tasks, verbose=True, memory=True)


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
