"""09 | CrewAI Tools

Read a local note with Python or CrewAI FileReadTool and retrieve one fact.
File access supplies context. Search, scraping and image generation require
different tools. The optional catalog lists which ones are installed.

Run from the repository root
    python 02_crewai/09_crewai_tools.py
    python 02_crewai/09_crewai_tools.py --tools

Try it yourself
    Search for a word missing from the note. Observe the fallback.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-tools/
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def lookup(text, term):
    return next(
        (line for line in text.splitlines() if term.lower() in line.lower()), "No match"
    )


def demo(folder):
    path = Path(folder) / "runbook.txt"
    path.write_text("Retries = 3\nTimeout = 8 seconds", encoding="utf-8")
    if "--tools" in sys.argv:
        import crewai_tools as toolkit

        print([name for name in dir(toolkit) if name.endswith("Tool")])
        text = toolkit.FileReadTool(file_path=str(path)).run()
    else:
        text = path.read_text(encoding="utf-8")
    result = lookup(text, "timeout")
    print(result)
    assert "8 seconds" in result


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        demo(directory)
