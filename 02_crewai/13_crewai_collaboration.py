"""13 | CrewAI Collaboration

Compare a sequential handoff with manager-led delegation.
Add --manager to the live command for the hierarchical process.
The same meal assignment makes the process change easier to observe.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/13_crewai_collaboration.py
    python 02_crewai/13_crewai_collaboration.py --live

Try it yourself
    Remove the protein from the proposed menu and check the review.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-collaboration/
"""

import os
import sys


def practice():
    dish = ["rice", "lentils", "carrots"]
    review = "approved" if "lentils" in dish else "add protein"
    print("Chef -> critic", dish, review)
    tasks = {"chef": "draft a meal", "critic": "check protein"}
    for role, job in tasks.items():
        print("Manager assigns", role, job)


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    from crewai import Process

    managed = "--manager" in sys.argv

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Chef",
            "Plan a vegetarian rice bowl with a protein source.",
            "Ingredients and method",
        ),
        (
            "Critic",
            "Review the menu for protein and presentation. Include the menu.",
            "Menu and verdict",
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
        process=Process.hierarchical if managed else Process.sequential,
        manager_llm=model if managed else None,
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
