"""16 | CrewAI CLI

Explore the installed CLI without generating or overwriting a project.
The default prints a suggested command sequence. The optional flag calls
only the help command. Run project creation manually in a new directory.

Run from the repository root
    python 02_crewai/16_crewai_cli.py
    python 02_crewai/16_crewai_cli.py --help-cli

Try it yourself
    Use crewai create crew --help to inspect the available flags.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/crewai-cli/
"""

import shutil
import subprocess
import sys


def main():
    for command in [
        "crewai --version",
        "crewai create crew study_team",
        "cd study_team",
        "crewai install",
        "crewai run",
    ]:
        print(command)
    if "--help-cli" in sys.argv:
        binary = shutil.which("crewai")
        if not binary:
            raise SystemExit("Install crewai and activate its virtual environment.")
        subprocess.run([binary, "--help"], check=True)


if __name__ == "__main__":
    main()
