"""03 | Agent Architectures

Separate perception, planning, tool use and verification.
A supervisor dispatches to a specialist by name. The verifier can reject
the proposal even if the planner chose a valid tool.

Run from the repository root
    python 01_agents/03_agent_architectures.py

Try it yourself
    Pass a report without a known service and inspect the fallback.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/agentic-ai-architecture/
"""


def perceive(report):
    return set(report.lower().split())


def plan(words):
    if "timeout" in words and "database" in words:
        return "database"
    return "triage"


def supervisor(report, tools):
    specialist = plan(perceive(report))
    proposal = tools[specialist]()
    # Every recommendation must cite a runbook.
    return proposal if proposal.get("source") else {"action": "request evidence"}


if __name__ == "__main__":
    tools = {
        "database": lambda: dict(action="Inspect pool usage", source="DB-12"),
        "triage": lambda: dict(action="Restart"),
    }
    for report in ["Database timeout", "Unknown issue"]:
        print(report, supervisor(report, tools))
