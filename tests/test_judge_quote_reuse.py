from autoeval.evaluators import judge
from autoeval.evaluators.judge import _transcript_spans, format_trace_for_judge, quote_in_trace
from autoeval.validation import _synthetic


def test_continuation_lines_stay_in_their_own_span():
    transcript = "TRACE_ID: x\nloose\nmore\n[step 0] USER: a\nb\n\nc\n  tool_event [step 1] f({}) -> [OK] r1\nr2\n[system]: s"
    assert _transcript_spans(transcript) == ["loose\nmore", "a\nb\n\nc", "f({})", "r1\nr2", "s"]


def test_shared_haystacks_give_the_same_answers():
    trace = _synthetic([{"name": "pay", "args": {"id": "A1"}, "result": {"status": "paid"}}], final_text="Paid.\nThanks!")
    transcript = format_trace_for_judge(trace)
    haystacks = judge._trace_haystacks(trace, transcript)
    for quote in ["paid. thanks!", '"status": "paid"', "refund", "", "ok", "please help ... paid", "[step 1] ASSISTANT:"]:
        assert quote_in_trace(quote, trace, haystacks=haystacks) == quote_in_trace(quote, trace, transcript)
