from autoeval.models import Message
from autoeval.redaction import redact_trace
from autoeval.replay.step_replay import _candidate_trace, _recorded_redaction
from autoeval.validation import _synthetic


def test_shared_recorded_state_matches_a_fresh_one_for_every_trial():
    trace = redact_trace(_synthetic([{"name": "mail", "args": {"to": "old@example.com"}}], final_text="Sent to old@example.com"))
    position = len(trace.messages) - 1
    recorded = _recorded_redaction(trace)
    for text in ["to new@example.com", "to other@example.com and old@example.com", "nothing private"]:
        reply = Message(role="assistant", step_index=position, content=text)
        args = (trace, list(trace.messages[:position]), position, reply, None)
        assert _candidate_trace(*args, recorded) == _candidate_trace(*args)
