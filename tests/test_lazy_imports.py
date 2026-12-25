import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "unwanted"),
    [
        ("autoeval.pytest_plugin", ["autoeval.sdk", "pydantic", "httpx", "jsonschema"]),
        ("autoeval.cli", ["fastapi", "uvicorn", "mcp.server"]),
    ],
)
def test_import_leaves_unused_stacks_unloaded(module, unwanted):
    code = f"import sys, {module}; print([m for m in {unwanted!r} if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_public_import_forms_still_work():
    code = (
        "import autoeval; from autoeval.sdk import AutoEval as real; ns = {}; "
        "exec('from autoeval import *', ns); from autoeval import AutoEval; "
        "assert AutoEval is real is autoeval.AutoEval is ns['AutoEval']; assert 'AutoEval' in dir(autoeval)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unknown_attribute_is_an_attribute_error():
    import autoeval

    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        autoeval.nope  # noqa: B018
