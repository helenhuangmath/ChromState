"""Run a tutorial source file and write it as Markdown with the real output of every step.

    python tools/run_tutorial.py docs/tutorials/01_simulation.src.md docs/tutorials/01_simulation.md

The source is Markdown in which some fenced blocks carry a tag after the language:

``` ```bash run``` ```       run in bash; shown with what it printed
``` ```bash quiet``` ```     run in bash; shown without its output
``` ```bash hidden``` ```    run in bash; not shown (copy figures, prepare files)
``` ```python run``` ```     run in Python; shown with what it printed (the value of a
                             last bare expression is printed, as in a notebook)
``` ```python hidden``` ```  run in Python; not shown

Blocks without a tag are copied unchanged. All blocks run in the current directory, the
bash blocks with ``set -e``, the Python blocks in one shared namespace. The run
stops at the first block that fails. ``REPO`` in the environment of the bash blocks is the
repository root.
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FENCE = re.compile(r"^```(\w+)[ \t]+(run|quiet|hidden)[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


def run_python(src: str, ns: dict) -> str:
    tree = ast.parse(src)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<block>", "exec"), ns)
        if last is not None:
            value = eval(compile(last, "<block>", "eval"), ns)
            if value is not None:
                print(value if isinstance(value, str) else repr(value))
    return buf.getvalue().rstrip()


def run_bash(src: str) -> str:
    env = dict(os.environ, REPO=REPO, COLUMNS="100")
    proc = subprocess.run(["bash", "-c", "set -e\n" + src], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, env=env)
    out = proc.stdout.rstrip()
    if proc.returncode != 0:
        raise RuntimeError(f"exit {proc.returncode}\n{out}")
    return out


def main() -> None:
    source, target = sys.argv[1], sys.argv[2]
    import pandas as pd

    pd.set_option("display.width", 100, "display.max_columns", 20, "display.max_rows", 40)
    text = open(source, encoding="utf-8").read()
    ns: dict = {"__name__": "__main__"}
    parts, pos = [], 0
    for i, m in enumerate(FENCE.finditer(text)):
        lang, mode, src = m.group(1), m.group(2), m.group(3).rstrip("\n")
        parts.append(text[pos:m.start()])
        pos = m.end()
        t0 = time.time()
        try:
            printed = run_bash(src) if lang == "bash" else run_python(src, ns)
        except Exception as exc:
            sys.stderr.write(f"block {i} failed:\n{src}\n{exc}\n")
            raise SystemExit(1) from exc
        sys.stderr.write(f"block {i} [{lang} {mode}] {time.time() - t0:.0f}s\n")
        # warnings name the source file by its full path on the machine that built the page
        printed = printed.replace(os.path.join(REPO, "src") + os.sep, "")
        if mode == "hidden":
            if printed:
                sys.stderr.write(printed + "\n")
            parts.append("")
            continue
        block = f"```{lang}\n{src}\n```"
        if printed and mode == "run":
            block += f"\n\n```text\n{printed}\n```"
        parts.append(block)
    parts.append(text[pos:])
    page = "".join(parts)
    page = re.sub(r"\n{3,}", "\n\n", page)
    header = (f"<!-- Built by tools/run_tutorial.py from {os.path.basename(source)}: every output "
              f"block below was printed by that run. Edit the source, not this file. -->\n\n")
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(header + page)


if __name__ == "__main__":
    main()
