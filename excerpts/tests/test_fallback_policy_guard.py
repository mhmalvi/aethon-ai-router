"""Tests for the gateway policy guard, against the example config and planted violations."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
import fallback_policy_guard as guard  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "litellm-config.example.yaml"

BRAND = """\
model_list:
  - model_name: aethon-fast
    litellm_params: { model: ollama_chat/llama3.2:3b, timeout: 25 }
  - model_name: task.brand-copy
    litellm_params: { model: openrouter/anthropic/claude-haiku-5.5, timeout: 25 }
"""


def _load(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return guard.load_config(path)


def test_example_config_passes_every_check():
    # Arrange
    data = guard.load_config(EXAMPLE)
    # Act / Assert
    assert guard.brand_copy_problems(data) == []
    assert guard.unbounded_rescue_legs(data) == []
    assert guard.aliases_over_caller_budget(data) == {}


def test_duplicate_yaml_keys_fail_closed(tmp_path):
    # Arrange: violating block first, clean block last (last-wins would hide it)
    text = BRAND + """\
router_settings:
  fallbacks:
    - task.brand-copy: ["aethon-fast"]
router_settings:
  fallbacks:
    - task.classify: ["cloud-flash"]
"""
    # Act / Assert
    with pytest.raises(AssertionError, match="duplicate key"):
        _load(tmp_path, text)


def test_wildcard_fallback_is_rejected(tmp_path):
    # Arrange
    data = _load(tmp_path, BRAND + 'router_settings:\n  fallbacks:\n    - "*": ["aethon-fast"]\n')
    # Act / Assert
    with pytest.raises(AssertionError, match="wildcard"):
        guard.fallback_map(data)


@pytest.mark.parametrize("section,key", [
    ("litellm_settings", "content_policy_fallbacks"),
    ("router_settings", "context_window_fallbacks"),
    ("litellm_settings", "fallbacks"),
])
def test_local_brand_copy_leg_is_caught_in_every_channel(tmp_path, section, key):
    # Arrange: router_settings.fallbacks is clean; the violation hides elsewhere
    text = BRAND + "router_settings:\n  fallbacks:\n    - task.classify: [\"cloud-flash\"]\n"
    if section == "router_settings":
        text += f"  {key}:\n    - task.brand-copy: [\"aethon-fast\"]\n"
    else:
        text += f"{section}:\n  {key}:\n    - task.brand-copy: [\"aethon-fast\"]\n"
    data = _load(tmp_path, text)
    # Act
    problems = guard.brand_copy_problems(data)
    # Assert
    assert any("LOCAL model: aethon-fast" in p for p in problems), problems


def test_transitive_local_leg_is_caught(tmp_path):
    # Arrange: brand copy -> approved cloud leg -> which itself chains to local
    text = BRAND + """\
  - model_name: cloud-brand-claude
    litellm_params: { model: openrouter/anthropic/claude-sonnet-5.5, timeout: 25 }
  - model_name: cloud-brand-deepseek
    litellm_params: { model: openrouter/deepseek/deepseek-v4.1-flash, timeout: 20 }
router_settings:
  fallbacks:
    - task.brand-copy: ["cloud-brand-claude", "cloud-brand-deepseek"]
    - cloud-brand-deepseek: ["aethon-fast"]
"""
    data = _load(tmp_path, text)
    # Act
    problems = guard.brand_copy_problems(data)
    # Assert
    assert problems == ["brand copy can reach a LOCAL model: aethon-fast"]


def test_rescue_leg_without_timeout_is_flagged(tmp_path):
    # Arrange: cloud-flash inherits request_timeout: 600
    text = """\
model_list:
  - model_name: task.classify
    litellm_params: { model: ollama_chat/llama3.2:3b, timeout: 8 }
  - model_name: cloud-flash
    litellm_params: { model: openrouter/anthropic/claude-haiku-5.5 }
litellm_settings:
  num_retries: 1
router_settings:
  fallbacks:
    - task.classify: ["cloud-flash"]
"""
    data = _load(tmp_path, text)
    # Act / Assert
    assert guard.unbounded_rescue_legs(data) == ["cloud-flash"]
    assert guard.aliases_over_caller_budget(data) == {"task.classify": 2 * (8 + 600)}
