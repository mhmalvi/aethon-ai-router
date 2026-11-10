"""Policy guard for the gateway config: no forbidden fallback can sneak in.

Excerpt from the private test module ``test_litellm_policy``. Sanitized and
trimmed:
  * kept: the duplicate-key-rejecting YAML loader, the merge of all six
    fallback channels with the wildcard ban, the transitive "brand copy can
    never reach a local model" walk, and the bounded-timeout / caller-budget
    checks;
  * removed: model bake-off guards (which local/cloud model each alias must
    run), price-table cross-checks, and the hard-coded config path. The
    original asserts inline; here each check returns a list of problems so it
    can be unit-tested against planted configs.
  * renamed: gateway aliases are spelled ``task.<class>`` here; production
    uses a hyphen after ``task``.

Requires PyYAML -- this module's whole job is to parse YAML correctly. (The
router client itself stays pure stdlib.)

Why each piece exists:
  * Hand-rolled text parsing was fooled twice (a decoy "fallbacks:" comment,
    and a valid same-indent YAML list), so the config is parsed structurally.
  * PyYAML -- and the gateway's own loader -- apply silent last-key-wins on a
    duplicate mapping key. A second ``router_settings:`` block would discard
    the real routing rules in production with nothing reporting it.
  * The gateway honours THREE fallback keys under TWO sections. Guarding only
    ``router_settings.fallbacks`` missed e.g. ``content_policy_fallbacks``:
    a content-filtered cover letter silently degraded to the 3B local model.
  * A ``"*"`` key is a default fallback for every model, so brand copy would
    get one without its name ever appearing in the file.
"""
from __future__ import annotations

from pathlib import Path

import yaml

#: The three fallback keys the gateway honours ...
FALLBACK_KEYS = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
#: ... each under both of these sections: six lookup points in total.
FALLBACK_SECTIONS = ("router_settings", "litellm_settings")

#: The only fallback chain brand copy may have: all cloud.
BRAND_COPY_ALIAS = "task.brand-copy"
BRAND_COPY_CHAIN = ["cloud-brand-claude", "cloud-brand-deepseek"]

#: Global request_timeout a model inherits when it declares none.
INHERITED_TIMEOUT = 600
#: The most generous client-side budget in task_policy.TASK_CLASSES.
MOST_PATIENT_CALLER = 180


class UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys anywhere in the document."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    f"found duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path: Path) -> dict:
    """Parse the gateway config, failing closed on duplicate keys.

    Raises:
        AssertionError: unparseable YAML, a duplicate key, or a non-mapping root.
    """
    try:
        data = yaml.load(Path(path).read_text(), Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise AssertionError(f"{path}: {exc}") from exc
    assert isinstance(data, dict), f"{path} did not parse to a YAML mapping"
    return data


def fallback_map(data: dict) -> dict[str, list[str]]:
    """Merge every fallback channel into ``{alias: [targets]}``.

    ``router_settings.fallbacks`` is the channel every version of the config has
    used, so its absence raises (absent must never read as empty). The other
    five lookup points are optional.

    Raises:
        AssertionError: missing primary block, malformed entry, or a ``"*"`` key.
    """
    router = data.get("router_settings")
    assert isinstance(router, dict), "router_settings block missing or not a mapping"
    assert router.get("fallbacks") is not None, "router_settings.fallbacks missing or null"

    result: dict[str, list[str]] = {}
    for section_name in FALLBACK_SECTIONS:
        section = data.get(section_name)
        if section is None:
            continue
        assert isinstance(section, dict), f"{section_name} is not a mapping"
        for key_name in FALLBACK_KEYS:
            entries = section.get(key_name)
            if entries is None:
                continue
            assert isinstance(entries, list), f"{section_name}.{key_name} is not a list"
            for entry in entries:
                assert isinstance(entry, dict) and len(entry) == 1, \
                    f"unexpected fallback entry in {section_name}.{key_name}: {entry!r}"
                alias, targets = next(iter(entry.items()))
                assert alias != "*", \
                    f"{section_name}.{key_name} uses a '*' wildcard fallback; forbidden"
                result[alias] = result.get(alias, []) + list(targets)
    return result


def model_params(data: dict) -> dict[str, dict]:
    """``{model_name: litellm_params}`` for every entry in model_list."""
    entries = data.get("model_list")
    assert isinstance(entries, list) and entries, "model_list is missing or empty"
    return {e["model_name"]: (e.get("litellm_params") or {}) for e in entries}


def local_aliases(data: dict) -> set[str]:
    """Aliases whose model runs on this box rather than a paid cloud."""
    return {name for name, block in model_params(data).items()
            if str(block.get("model", "")).startswith(("ollama/", "ollama_chat/"))}


def brand_copy_problems(data: dict) -> list[str]:
    """Brand copy must fall back only along the approved cloud chain.

    Follows every leg's OWN fallbacks transitively: the guarantee must not rely
    on the gateway declining to chain a fallback's fallbacks.
    """
    fallbacks = fallback_map(data)
    local = local_aliases(data)
    problems = []
    chain = fallbacks.get(BRAND_COPY_ALIAS)
    if chain != BRAND_COPY_CHAIN:
        problems.append(f"{BRAND_COPY_ALIAS} must fall back along {BRAND_COPY_CHAIN}, found {chain}")
    seen, todo = set(), [BRAND_COPY_ALIAS]
    while todo:
        leg = todo.pop()
        if leg in seen:
            continue
        seen.add(leg)
        if leg in local:
            problems.append(f"brand copy can reach a LOCAL model: {leg}")
        todo.extend(fallbacks.get(leg, []))
    return problems


def unbounded_rescue_legs(data: dict) -> list[str]:
    """Fallback destinations with no timeout shorter than the global one.

    A rescue leg shares the client budget of whatever it rescues; inheriting
    request_timeout: 600 means the rescue itself can hang. Measured: a stalled
    chain made a single-process API unreachable for every other caller.
    """
    params = model_params(data)
    destinations = {t for targets in fallback_map(data).values() for t in targets}
    return sorted(name for name in destinations
                  if (params.get(name) or {}).get("timeout", INHERITED_TIMEOUT)
                  >= INHERITED_TIMEOUT)


def aliases_over_caller_budget(data: dict) -> dict[str, float]:
    """Task aliases whose whole chain can outlast the most patient caller.

    Worst case per alias = sum over (alias + its fallbacks) of
    timeout x (num_retries + 1).
    """
    params = model_params(data)
    attempts = (data.get("litellm_settings") or {}).get("num_retries", 0) + 1
    over = {}
    for alias, targets in fallback_map(data).items():
        if not alias.startswith("task."):
            continue
        total = sum((params.get(n) or {}).get("timeout", INHERITED_TIMEOUT) * attempts
                    for n in [alias, *targets])
        if total > MOST_PATIENT_CALLER:
            over[alias] = total
    return over
