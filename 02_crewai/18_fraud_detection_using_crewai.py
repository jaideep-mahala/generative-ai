"""18 | Fraud Detection Using CrewAI

Read synthetic purchases and report anomalies for human review.
The sample rule flags a new device combined with a high amount.
This educational threshold cannot establish fraud.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/18_fraud_detection_using_crewai.py
    python 02_crewai/18_fraud_detection_using_crewai.py --live

Try it yourself
    Increase T3 to 15000. Why does it still pass?

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/fraud-detection-using-crewai/
"""

import csv
import os
import sys
from pathlib import Path

DATA = Path(__file__).with_name("transactions.csv")


def practice():
    with DATA.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    flagged = [
        row["id"]
        for row in rows
        if int(row["inr"]) >= 10000 and row["new_device"] == "yes"
    ]
    print("Manual review", flagged)
    assert flagged == ["T2"]


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    from crewai_tools import FileReadTool

    tools = [FileReadTool(file_path=str(DATA))]

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Collector",
            "Read the synthetic transactions file with the tool.",
            "All IDs, amounts and device flags",
        ),
        (
            "Reviewer",
            "Flag only new devices with purchases of at least INR 10000.",
            "IDs and rule matches",
        ),
        (
            "Reporter",
            "Describe evidence and recommend human review without claiming fraud.",
            "Brief review report",
        ),
    ]
    for role, objective, output in jobs:
        worker = Agent(
            role=role,
            goal=objective,
            backstory=f"You are the team's {role}. Explain assumptions and flag missing inputs.",
            llm=model,
            tools=tools if not agents else [],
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
