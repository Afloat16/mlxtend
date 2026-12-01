import json
import os
from pathlib import Path
import re
import subprocess
import sys

CONFIG = json.loads("{\"source\":\"4be5653103e437eca70fddccaa9fabf42f53ed96\",\"tree\":\"339bbfb06efb4357fe5de286bd7184a0b766fef1\",\"baseline\":\"243f619bf8497cef2932958a133815edee844442\",\"prefix\":[\"uv\",\"run\",\"--frozen\",\"--group\",\"dev\",\"python\"],\"production\":[\"mlxtend/evaluate/bias_variance_decomp.py\",\"mlxtend/evaluate/bootstrap_point632.py\"],\"changed\":[\"mlxtend/evaluate/bias_variance_decomp.py\",\"mlxtend/evaluate/bootstrap_point632.py\",\"mlxtend/evaluate/tests/test_bootstrap_fit_params.py\"],\"focused\":[\"mlxtend/evaluate/tests/test_bootstrap_fit_params.py\",\"mlxtend/evaluate/tests/test_bootstrap_point632.py\",\"mlxtend/evaluate/tests/test_bias_variance_decomp.py\",\"-k\",\"not keras\"],\"regression\":\"mlxtend/evaluate/tests/test_bootstrap_fit_params.py\",\"selector\":\"preserves_non_sample_fit_parameters\",\"expected_failed\":8,\"expected_passed\":8,\"broad\":[\"mlxtend\"]}")
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["GITHUB_ACTIONS_CI"] = "true"
failures = []


def execute(label, args, expected=0):
    print("\\n=== " + label + " ===", flush=True)
    print("COMMAND " + json.dumps(args), flush=True)
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, flush=True)
    print("EXIT " + str(result.returncode), flush=True)
    if result.returncode != expected:
        failures.append(label + ": exit " + str(result.returncode))
    return result


def source_check(label):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], text=True)
    print("SOURCE " + label + " " + head + " " + tree + " dirty=" + repr(dirty), flush=True)
    if head != CONFIG["source"] or tree != CONFIG["tree"] or dirty:
        raise RuntimeError("source changed at " + label)


source_check("start")
execute("versions", CONFIG["prefix"] + ["-c", "import sys,numpy,pandas,sklearn; print(sys.version); print(numpy.__version__, pandas.__version__, sklearn.__version__)"])
execute("black", CONFIG["prefix"] + ["-m", "black", "--check", "--diff"] + CONFIG["changed"])
if not CONFIG["broad"] is None:
    execute("isort", CONFIG["prefix"] + ["-m", "isort", "-p", "mlxtend", "--check", "--diff", "--line-length", "88", "--multi-line", "3", "--py", "39", "--profile", "black"] + CONFIG["changed"])
execute("flake8", CONFIG["prefix"] + ["-m", "flake8"] + CONFIG["changed"])
execute("whitespace", ["git", "diff", "--check", CONFIG["baseline"], CONFIG["source"]])
source_check("before-baseline-control")
saved = {p: Path(p).read_bytes() for p in CONFIG["production"]}
try:
    for p in CONFIG["production"]:
        Path(p).write_bytes(subprocess.check_output(["git", "show", CONFIG["baseline"] + ":" + p]))
    result = execute(
        "baseline production with new regression tests",
        CONFIG["prefix"] + ["-m", "pytest", "-q", CONFIG["regression"], "-k", CONFIG["selector"]],
        expected=1,
    )
    expected = str(CONFIG["expected_failed"]) + " failed"
    if not re.search(r"(?<![0-9])" + re.escape(expected) + r"(?![0-9])", result.stdout):
        failures.append("baseline did not reproduce exactly " + expected)
    if CONFIG["expected_passed"] and (str(CONFIG["expected_passed"]) + " passed") not in result.stdout:
        failures.append("baseline control pass count mismatch")
finally:
    for p, data in saved.items():
        Path(p).write_bytes(data)
source_check("restored")
execute("fixed focused regression suite", CONFIG["prefix"] + ["-m", "pytest", "-q"] + CONFIG["focused"])
source_check("after-focused")
if CONFIG["broad"] is not None:
    execute("full repository unit tests", CONFIG["prefix"] + ["-m", "pytest", "-q"] + CONFIG["broad"])
source_check("complete")
if failures:
    raise SystemExit("VALIDATION_FAILED " + json.dumps(failures))
print("VALIDATION_COMPLETE " + CONFIG["source"] + " " + CONFIG["tree"], flush=True)
