"""21 | Introduction To n8n

Rehearse a webhook, transformation and conditional route locally.
The optional POST sends one synthetic payload to a local n8n test webhook.
Create a POST Webhook node with path queue and click Listen for test event.

Run from the repository root
    python 03_automation/21_introduction_to_n8n.py
    python 03_automation/21_introduction_to_n8n.py --post

Try it yourself
    Change depth to 10 and compare the route.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/what-is-n8n/
"""

import json
import sys
from urllib.request import Request, urlopen


def transform(event):
    depth = int(event["depth"])
    return {**event, "priority": "high" if depth > 50 else "normal"}


if __name__ == "__main__":
    event = {"service": "checkout", "depth": 72}
    print("Local preview", transform(event))
    if "--post" in sys.argv:
        request = Request(
            "http://localhost:5678/webhook-test/queue",
            data=json.dumps(event).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=10) as response:
            print("n8n returned", response.status)
