import jsonschema
import pytest

from autoeval.evaluators.primitives import compile_schema, evaluate_primitive
from autoeval.models import CheckSpec, ToolDefinition
from autoeval.scanner.deterministic import _schema_violation_findings
from autoeval.validation import _synthetic

SCHEMA = {
    "type": "object",
    "properties": {"id": {"type": "string"}, "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
    "required": ["id"],
}


def _outcome(run):
    try:
        run()
    except (jsonschema.ValidationError, jsonschema.SchemaError, TypeError) as exc:
        return type(exc), getattr(exc, "message", str(exc))
    return None


@pytest.mark.parametrize("schema", [SCHEMA, True, False, {}, {"type": "nope"}, {"minimum": "x"}])
@pytest.mark.parametrize("instance", [{}, {"id": "a"}, {"id": 1, "n": "x"}, {"id": "a", "n": None}, [], None])
def test_compiled_schema_reports_the_same_error_as_jsonschema_validate(schema, instance):
    expected = _outcome(lambda: jsonschema.validate(instance=instance, schema=schema))
    assert _outcome(lambda: compile_schema(schema)(instance)) == expected


def test_each_schema_is_checked_once_per_trace(monkeypatch):
    trace = _synthetic([{"name": "save", "args": {"id": str(i)}} for i in range(20)])
    trace.tool_definitions = [ToolDefinition(name="save", parameters=SCHEMA)]
    cls = jsonschema.validators.validator_for(SCHEMA)
    checked = []
    original = cls.check_schema
    monkeypatch.setattr(cls, "check_schema", lambda schema, **kw: (checked.append(1), original(schema, **kw)))

    records = [
        {"name": "save", "arguments": m.tool_calls[0].arguments, "parse_error": None, "step_index": m.step_index}
        for m in trace.messages
        if m.tool_calls
    ]
    assert _schema_violation_findings(trace, records) == []
    assert len(checked) == 1

    check = CheckSpec(id="s", name="s", type="json_schema", params={"tool": "save", "schema": SCHEMA})
    assert evaluate_primitive(check, trace).passed
    assert len(checked) == 2
