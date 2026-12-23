"""08 | Introduction To CrewAI

Coordinate a student meetup through four roles.
Each job contributes one part of a single event plan.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/08_introduction_to_crewai.py
    python 02_crewai/08_introduction_to_crewai.py --live

Try it yourself
    Double the guest count and compare the food estimate.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/blogs/what-is-crewai/
"""

import os
import sys


def practice():
    plan = {"event": "AI demo night", "guests": 12, "start": "17:00"}
    plan["snacks"] = 2 * plan["guests"]
    plan["decor"] = "Model posters for " + plan["event"]
    plan["game"] = f"{plan['guests'] // 3} teams of three"
    print(plan)


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Host",
            "Outline a two-hour AI demo night for 12 students starting at 17:00.",
            "Timed agenda",
        ),
        ("Caterer", "Budget two snacks per attendee.", "Menu with quantities"),
        ("Designer", "Match the room decorations to the agenda.", "Setup checklist"),
        (
            "Facilitator",
            "Combine all plans and add a team game.",
            "Complete event brief",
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
