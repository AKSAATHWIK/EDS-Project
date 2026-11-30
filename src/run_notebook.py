"""Execute a notebook top to bottom (working directory = project root) and save it with outputs.

Usage: python -I src/run_notebook.py <in_ipynb> <out_ipynb> [timeout_seconds]
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

src, dst = sys.argv[1], sys.argv[2]
timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 1800
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": root}})
try:
    client.execute()
finally:
    nbformat.write(nb, dst)
print(f"executed and saved {dst}")
