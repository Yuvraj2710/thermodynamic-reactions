"""The README's Python examples run, and print what their comments show."""

import contextlib
import io
import re
import tokenize
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def python_blocks():
    return re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)


def shown(block):
    """The output the block's comments show. Only a print line may carry one,
    so that every value the README shows is one the example really prints."""
    lines = block.splitlines()
    comments = []
    for token in tokenize.generate_tokens(io.StringIO(block).readline):
        if token.type == tokenize.COMMENT:
            line = lines[token.start[0] - 1]
            assert line.lstrip().startswith("print("), f"a comment off a print line: {line!r}"
            comments.append(token.string.lstrip("#").strip())
    return comments


def test_readme_examples_run_and_print_what_they_show():
    blocks = python_blocks()
    assert len(blocks) >= 5
    namespace = {}
    for block in blocks:
        if "config[" in block:
            continue    # edits a column configuration that the solver's own tools make
        expected = shown(block)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(block, str(README), "exec"), namespace)
        assert printed.getvalue().splitlines() == expected
