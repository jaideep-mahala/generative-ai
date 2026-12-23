"""22 | Automated Email Classifier With n8n

Simulate email classification with rules and produce n8n-style items.
Meeting requests get a draft calendar action. Leave requests get a draft
HR action. Ambiguous mail is held for review. No email or invite is sent.

Run from the repository root
    python 03_automation/22_automated_email_classifier_with_n8n.py

Try it yourself
    Test a subject mentioning both leave and a meeting.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/automated-email-classifier-project-in-n8n/
"""

import json
import re


def classify(subject):
    words = set(re.findall(r"[a-z]+", subject.lower()))
    meeting = bool(words & {"meeting", "sync", "appointment"})
    leave = bool(words & {"leave", "vacation"})
    if meeting == leave:
        return "review"
    return "meeting" if meeting else "leave"


def route(subject):
    label = classify(subject)
    actions = {
        "meeting": "draft_calendar_event",
        "leave": "draft_hr_request",
        "review": "hold",
    }
    return {"json": {"subject": subject, "label": label, "action": actions[label]}}


if __name__ == "__main__":
    messages = [
        "Team sync at noon",
        "Leave request",
        "Meeting about leave",
        "Newsletter",
    ]
    items = [route(subject) for subject in messages]
    print(json.dumps(items, indent=2))
    assert [item["json"]["label"] for item in items] == [
        "meeting",
        "leave",
        "review",
        "review",
    ]
