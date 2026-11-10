"""Tests for validation, escalation, attribution and fail-closed brand copy."""
import sqlite3

import pytest

import router_client as rc
import usage_ledger
from task_policy import BrandCopyUnavailable


class FakeTransport:
    """Records requests and replays scripted ``(content, headers)`` responses."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, payload, timeout, headers):
        self.calls.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content, resp_headers = reply
        body = {"model": payload["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        return body, resp_headers


LOCAL = {"x-litellm-model-name": "ollama_chat/llama3.2:3b"}
CLOUD = {"x-litellm-model-name": "openrouter/mistralai/mistral-small-3.2-24b-instruct"}


def test_classify_accepts_chatty_local_answer_and_returns_canonical_label():
    # Arrange: small models answer 'Yes.' rather than 'yes'
    transport = FakeTransport(("  'Yes.' ", LOCAL))
    # Act
    label = rc.classify("Is this B2B?", allowed=("yes", "no"), transport=transport)
    # Assert
    assert label == "yes"
    assert len(transport.calls) == 1


def test_classify_escalates_off_menu_answer_to_cloud_alias():
    # Arrange
    transport = FakeTransport(("Well, it depends...", LOCAL), ("no", CLOUD))
    provenance = {}
    # Act
    label = rc.classify("Is this B2B?", allowed=("yes", "no"),
                        transport=transport, provenance=provenance)
    # Assert
    assert label == "no"
    assert transport.calls[1]["model"] == rc.CLOUD_ALIAS
    assert provenance["backend"] == "cloud" and provenance["escalated"] is True


def test_classify_raises_when_cloud_is_also_off_menu():
    # Arrange
    transport = FakeTransport(("maybe", LOCAL), ("perhaps", CLOUD))
    # Act / Assert
    with pytest.raises(ValueError):
        rc.classify("Is this B2B?", allowed=("yes", "no"), transport=transport)


def test_extract_retries_locally_once_then_escalates():
    # Arrange: two unparseable local answers, then valid cloud JSON in fences
    transport = FakeTransport(("not json", LOCAL), ('{"name": 1}', LOCAL),
                              ('```json\n{"name": "A", "email": "a@example.com"}\n```', CLOUD))
    # Act
    result = rc.extract("...", required_keys=("name", "email"), transport=transport)
    # Assert
    assert result == {"name": "A", "email": "a@example.com"}
    assert [c["model"] for c in transport.calls] == ["task.extract", "task.extract", rc.CLOUD_ALIAS]


def test_backend_comes_from_header_not_body():
    # Arrange: body echoes the alias, header says a cloud model answered
    headers = {"X-LiteLLM-Model-Name": "openrouter/anthropic/claude-haiku-5.5"}
    # Act
    _, lowered = rc._split_response(({}, headers))
    backend, resolved = rc.backend_of(lowered)
    # Assert
    assert backend == "cloud" and resolved.endswith("claude-haiku-5.5")


def test_missing_header_is_unknown_never_guessed():
    # Arrange / Act / Assert
    assert rc.backend_of({}) == (rc.UNKNOWN_BACKEND, "")


def test_cloud_row_is_logged_under_the_resolved_model_so_it_can_be_costed():
    # Arrange
    transport = FakeTransport(("yes", CLOUD))
    # Act
    rc.chat("classify", "q", transport=transport)
    # Assert
    with sqlite3.connect(usage_ledger.DB_PATH) as conn:
        service, model, cost = conn.execute(
            "SELECT service, model, cost_usd FROM usage").fetchone()
    assert (service, model) == ("openrouter", "mistralai/mistral-small-3.2-24b-instruct")
    assert cost > 0


def test_chat_rejects_a_200_with_no_text():
    # Arrange
    transport = FakeTransport(("   ", LOCAL))
    # Act / Assert
    with pytest.raises(ValueError):
        rc.chat("classify", "q", transport=transport)


def test_brand_copy_raises_instead_of_degrading():
    # Arrange: the whole gateway chain is down and there is no rescue
    transport = FakeTransport(ConnectionError("gateway down"))
    # Act / Assert
    with pytest.raises(BrandCopyUnavailable):
        rc.brand_copy("Write a cover letter", transport=transport)


def test_brand_copy_hands_a_failed_cloud_chain_to_the_claude_rescue():
    # Arrange
    transport = FakeTransport(ConnectionError("gateway down"))
    # Act
    text = rc.brand_copy("brief", transport=transport, claude=lambda p: "Dear team,")
    # Assert
    assert text == "Dear team,"


def test_brand_copy_raises_when_rescue_returns_empty_text():
    # Arrange
    transport = FakeTransport(ConnectionError("gateway down"))
    # Act / Assert
    with pytest.raises(BrandCopyUnavailable):
        rc.brand_copy("brief", transport=transport, claude=lambda p: "  ")
