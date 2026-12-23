"""02 | Agentic AI vs Traditional AI

Compare a one-shot prediction with an agent that checks its action.
Both paths share the same classifier. Only the loop can observe a second
measurement and decide whether to escalate. All readings are synthetic.

Run from the repository root
    python 01_agents/02_agentic_ai_vs_traditional_ai.py

Try it yourself
    Change the last reading to 92 and watch the escalation.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/agentic-ai-vs-traditional-ai/
"""


def classify(cpu):
    return "busy" if cpu >= 80 else "normal"


def respond(samples):
    for cpu in samples:
        print("Observed", cpu)
        if classify(cpu) == "normal":
            return "resolved"
        print("Request another worker in simulation, then measure again")
    return "escalate"


if __name__ == "__main__":
    samples = [97, 86, 55]
    print("Prediction:", classify(samples[0]))
    print("Outcome:", respond(samples))
    assert respond([99]) == "escalate"
