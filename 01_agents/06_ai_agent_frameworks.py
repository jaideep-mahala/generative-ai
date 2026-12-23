"""06 | AI Agent Frameworks

Run the same routing task with Python functions or a LangGraph state graph.
The graph makes the branch explicit. A crew would assign these functions
to roles, while a conversation framework would pass the state as messages.

Run from the repository root
    python 01_agents/06_ai_agent_frameworks.py
    python 01_agents/06_ai_agent_frameworks.py --graph

Try it yourself
    Add a third branch for deployment errors.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/ai-agent-frameworks/
"""

import sys
from typing import TypedDict


class Ticket(TypedDict, total=False):
    text: str
    team: str


def route(ticket):
    return "database" if "sql" in ticket["text"].lower() else "support"


def build():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(Ticket)
    for team in ["database", "support"]:
        # Capture each team now, before the loop advances.
        def assign(state, value=team):
            return {"team": value}

        graph.add_node(team, assign)
        graph.add_edge(team, END)
    graph.add_conditional_edges(
        START, route, {"database": "database", "support": "support"}
    )
    return graph.compile()


if __name__ == "__main__":
    graph = build() if "--graph" in sys.argv else None
    for text in ["SQL error", "Missing invoice"]:
        ticket = {"text": text}
        answer = graph.invoke(ticket)["team"] if graph else route(ticket)
        assert answer == route(ticket)
        print(text, answer)
