"""Use a real stdio client against the installed package."""

import json
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.asyncio
async def test_agent_can_complete_a_run_over_stdio(tmp_path):
    rows = [
        {"trace_id": str(i), "prompt": f"Request {i}", "response": "" if i == 2 else "done"}
        for i in range(10)
    ]
    (tmp_path / "input.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for row in rows:
        row["response"] = "done"
    (tmp_path / "candidate.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "autoeval", "mcp"], cwd=str(tmp_path)
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = await client.list_tools()
        assert {"baseline", "evaluate_candidate", "validate_suite", "compare"} <= {
            t.name for t in tools.tools
        }

        async def call(tool, **args):
            result = await client.call_tool(tool, args)
            assert not getattr(result, "is_error", getattr(result, "isError", False)), (
                result.content
            )
            return json.loads(result.content[0].text)

        assert (await call("import_traces", path="input.jsonl"))["imported_count"] == 10
        assert (await call("discover"))["status"] == "validated"
        assert (await call("validate_suite"))["status"] == "validated"
        assert (await call("baseline", save="main"))["failed"] == 1
        assert (await call("evaluate_candidate", path="candidate.jsonl", save="fix"))["failed"] == 0
        diff = await call("compare", baseline="main", candidate="fix")
        assert diff["fixed"] == 1 and diff["broke"] == 0
        summary = await call("run_evals", prod_sample_size=0)
        assert summary["regression_n"] == 10 and "verdicts" not in summary
        assert len(json.dumps(summary)) < 2000
