"""10 | Creating Custom Tools For CrewAI

Wrap a typed arithmetic function as a CrewAI tool.
The first agent gets the tool. The writer receives the result as context.
Explicit operations keep arbitrary Python expressions out of the calculator.
Default mode uses local rules. The --live option uses CrewAI and a paid API.

Run from the repository root
    python 02_crewai/10_creating_custom_tools_for_crewai.py
    python 02_crewai/10_creating_custom_tools_for_crewai.py --live

Try it yourself
    Try zero units and a negative price.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/creating-custom-tools-for-crewai/
"""

import os
import sys


def invoice(units: int, price: int, delivery: int) -> int:
    """Multiply quantity by unit price and add a flat delivery fee, all in rupees."""
    if min(units, price, delivery) < 0:
        raise ValueError("Inputs must be nonnegative")
    return units * price + delivery


def practice():
    total = invoice(12, 8, 15)
    assert total == 111
    print(f"12 items at INR 8 plus INR 15 delivery cost INR {total}.")


def build_crew():
    """Construct the real agents only when the framework is requested."""
    from crewai import Agent, Crew, Task

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    agents = []
    tasks = []

    from crewai.tools import tool

    tools = [tool("Invoice total")(invoice)]

    # Each specification describes one role, its assignment and the handoff format.
    jobs = [
        (
            "Analyst",
            "Use the invoice tool for 12 units at INR 8 plus INR 15 delivery.",
            "Itemized arithmetic",
        ),
        ("Writer", "Explain the total to the customer.", "A short receipt"),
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
