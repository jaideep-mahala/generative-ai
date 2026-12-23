"""17 | CrewAI Flow

Pass a cuisine to a dish selector and then to a cooking tip.
The decorated methods execute when the previous event finishes. Keeping
the transformations deterministic lets you compare both execution paths.

Run from the repository root
    python 02_crewai/17_crewai_flow.py
    python 02_crewai/17_crewai_flow.py --flow

Try it yourself
    Add a cuisine and matching tip to the dictionaries.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-flow/
"""

import sys

DISHES = {"Indian": "poha", "Italian": "risotto"}
TIPS = {
    "poha": "Rinse briefly before steaming.",
    "risotto": "Add warm stock gradually.",
}


def run_flow():
    from crewai.flow.flow import Flow, listen, start

    class Recipe(Flow):
        @start()
        def choose(self):
            return "Indian"

        @listen(choose)
        def select(self, cuisine):
            return DISHES[cuisine]

        @listen(select)
        def advise(self, dish):
            return dish, TIPS[dish]

    return Recipe().kickoff()


if __name__ == "__main__":
    dish = DISHES["Indian"]
    expected = (dish, TIPS[dish])
    result = run_flow() if "--flow" in sys.argv else expected
    print(result)
    assert result == expected
