import contextlib
import io
import json
import traceback
from pathlib import Path


NOTEBOOK_PATH = Path("final_timeseries_project.ipynb")


def display(*objects):
    """Small display replacement for non-IPython execution."""
    for obj in objects:
        print(obj)


def make_stream_output(text):
    return {"output_type": "stream", "name": "stdout", "text": text}


def make_error_output(exc):
    return {
        "output_type": "error",
        "ename": exc.__class__.__name__,
        "evalue": str(exc),
        "traceback": traceback.format_exc().splitlines(),
    }


nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
env = {"display": display, "__name__": "__main__"}
execution_count = 1

for index, cell in enumerate(nb["cells"], start=1):
    if cell["cell_type"] != "code":
        continue
    stdout = io.StringIO()
    cell["execution_count"] = execution_count
    execution_count += 1
    try:
        with contextlib.redirect_stdout(stdout):
            exec(compile(cell["source"], f"cell_{index}", "exec"), env)
    except Exception as exc:
        text = stdout.getvalue()
        outputs = []
        if text:
            outputs.append(make_stream_output(text))
        outputs.append(make_error_output(exc))
        cell["outputs"] = outputs
        NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    text = stdout.getvalue()
    cell["outputs"] = [make_stream_output(text)] if text else []

NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print("Notebook executed successfully.")
