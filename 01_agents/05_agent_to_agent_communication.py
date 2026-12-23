"""05 | Agent To Agent Communication

Model discovery, task tracking and artifact delivery with local messages.
This is a simplified simulation of A2A concepts. It omits protocol transport,
authentication and SDK-specific message schemas.

Run from the repository root
    python 01_agents/05_agent_to_agent_communication.py

Try it yourself
    Send the same ID twice and check that work executes once.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/agent2agent-a2a/
"""

import json

CARD = {"name": "Ticket router", "skills": ["route"]}


def receive(payload, completed):
    request = json.loads(payload)
    key = request["id"]
    if key in completed:
        return completed[key]
    if request["skill"] not in CARD["skills"]:
        return {"id": key, "state": "rejected"}
    print(key, "working")
    team = "platform" if "pod" in request["text"] else "support"
    completed[key] = {"id": key, "state": "completed", "artifact": {"team": team}}
    return completed[key]


if __name__ == "__main__":
    cache = {}
    message = json.dumps(dict(id="T17", skill=CARD["skills"][0], text="pod pending"))
    print(CARD, receive(message, cache))
    print("Replay", receive(message, cache))
    assert len(cache) == 1
