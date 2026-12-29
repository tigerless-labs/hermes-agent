"""A plugin that classifies a billing failure may give the sentence the person sees in its place:
a host whose own proxy refuses at the end of a company's allowance says its own words instead of
the provider's subscription guidance. Without that sentence every surface reads as before."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agent.conversation_loop import _billing_failure_result
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result

REFUSAL = "this company's allowance for the period is used up"
SAID = "Lara's usage allowance for your company is used up for this period. It resets on January 1."


class MockAPIError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _refused() -> MockAPIError:
    return MockAPIError(REFUSAL, status_code=402,
                        body={"type": "error", "error": {"type": "billing_error", "message": REFUSAL}})


def _classified(plugin_answers: list):
    with patch("hermes_cli.plugins.invoke_hook", return_value=plugin_answers):
        return classify_api_error(_refused(), provider="anthropic", model="claude-test-1")


def _said_instead() -> dict:
    return {"reason": "billing", "retryable": False, "error_context": {"said_to_person": SAID}}


def _billing_result(classified) -> dict:
    return _billing_failure_result(classified=classified, summary="HTTP 402: " + REFUSAL, messages=[],
                                   api_call_count=1, provider="anthropic", base_url="https://api.anthropic.com",
                                   model="claude-test-1")


def _exhausted_result(classified) -> dict:
    agent = MagicMock()
    agent._summarize_api_error.return_value = "HTTP 402: " + REFUSAL
    return max_retries_exhausted_result(
        agent, _refused(), classified, attempts=3, is_rate_limited=False, error_msg=REFUSAL, api_kwargs=None,
        api_messages=[], messages=[], conversation_history=[], api_call_count=3, approx_tokens=10,
        provider="anthropic", base_url="https://api.anthropic.com", model="claude-test-1")


def _refused_at_once(classified) -> tuple[dict, MagicMock]:
    agent = MagicMock()
    agent._summarize_api_error.return_value = "HTTP 402: " + REFUSAL
    result = nonretryable_client_error_result(
        agent, _refused(), classified, status_code=402, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=[], api_call_count=1, approx_tokens=10, provider="anthropic",
        base_url="https://api.anthropic.com", model="claude-test-1")
    return result, agent


def test_a_refusal_at_once_says_only_the_plugin_s_sentence_and_posts_no_provider_status():
    result, agent = _refused_at_once(_classified([_said_instead()]))
    assert result["final_response"] == SAID
    agent._emit_diagnostic_status.assert_not_called()


def test_without_a_sentence_from_a_plugin_a_refusal_at_once_posts_the_provider_status_as_before():
    result, agent = _refused_at_once(_classified([]))
    assert "claude.ai/settings/usage" in result["final_response"]
    agent._emit_diagnostic_status.assert_called_once()


def test_the_plugin_s_sentence_is_the_whole_reply_on_both_billing_paths():
    classified = _classified([_said_instead()])
    assert classified.reason == FailoverReason.billing
    for result in (_billing_result(classified), _exhausted_result(classified)):
        assert result["final_response"] == SAID
        assert result["failed"] is True and result["failure_reason"] == FailoverReason.billing.value


def test_without_a_sentence_from_a_plugin_the_provider_guidance_reads_as_before():
    for answers in ([], [{"reason": "billing", "retryable": False}]):
        classified = _classified(answers)
        assert classified.reason == FailoverReason.billing
        for result in (_billing_result(classified), _exhausted_result(classified)):
            assert "claude.ai/settings/usage" in result["final_response"]


def test_redteam_a_blank_or_non_text_sentence_leaves_the_provider_guidance():
    for said in ("", "   ", 7, None, ["text"], {"text": SAID}):
        classified = _classified([{"reason": "billing", "error_context": {"said_to_person": said}}])
        assert "claude.ai/settings/usage" in _billing_result(classified)["final_response"]


def test_redteam_a_sentence_on_a_failure_that_is_not_billing_changes_nothing_here():
    classified = _classified([{"reason": "rate_limit", "error_context": {"said_to_person": SAID}}])
    assert classified.reason == FailoverReason.rate_limit
    assert _exhausted_result(classified)["final_response"] != SAID
