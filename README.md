<!-- repo-card -->
![aethon-ai-router](docs/assets/social-card.png)

# Aethon AI Router

A local-first LLM routing spine: every pipeline on the server asks for a *kind of work* (classify, extract, judgment, brand copy ...) and the router decides whether a local model or a cloud model does it, checks the answer, escalates when it fails, and records the call in a shared cost ledger.

Status: running in production on a self-hosted server since July 2026.

**Case study** (problem, build, screens and honest result): [aethonautomation.com/work/ai-model-router](https://aethonautomation.com/work/ai-model-router)

## Problem

A single server runs many independent automation pipelines (outreach, job applications, content, inbox triage), each in its own Python virtualenv and each calling LLM vendors directly. That made three things hard. Cost: cheap mechanical work (yes/no gates, label menus, JSON extraction) went to paid cloud models. Availability: when a cloud vendor's prepaid balance ran out, every pipeline failed at once. Risk: an earlier "use local models" helper made each author opt in through environment flags that defaulted to off, so almost nothing used it. Where something did fall back to a small local model, it could put fluent, wrong text in front of an employer under the operator's name. The fix had to work from every venv, keep employer-facing text off local models, and let an operator move a whole class of work between vendors without touching pipeline code.

## Architecture

```mermaid
flowchart LR
    subgraph Pipelines["Pipelines (separate venvs)"]
        P1[outreach]
        P2[job applications]
        P3[content / inbox]
    end

    P1 & P2 & P3 -->|"classify / extract / judgment / brand_copy"| C["Router client<br/>(stdlib Python)<br/>policy table, validation,<br/>escalation, attribution"]

    C -->|"task alias"| G["LiteLLM gateway<br/>fallback chains,<br/>per-leg timeouts"]
    C -->|"embed"| O
    C -->|"rerank"| R["Infinity reranker"]

    G -->|"local legs"| O["Ollama<br/>llama3.2:3b, bge-m3,<br/>qwen2.5vl"]
    G -->|"cloud legs"| OR["OpenRouter<br/>Claude Haiku / Sonnet,<br/>DeepSeek, Mistral Small"]
    G -.->|"metadata-only traces"| LF["Langfuse"]

    C -->|"brand_copy: whole chain failed"| CL["Claude Code CLI<br/>(headless)"]
    C -->|"every call, never raises"| L[("SQLite ledger<br/>WAL mode")]

    T["Policy guard tests<br/>(PyYAML)"] -.->|"reject forbidden fallbacks"| G
```

- **Router client** (`aethon_ai`, excerpted as `task_policy.py` + `router_client.py`): pure standard library, so any pipeline venv can import it. A call site names a task class. A frozen policy table maps it to a gateway alias, a client timeout, and whether a local model may ever serve it.
- **LiteLLM gateway** (Docker, loopback only): one OpenAI-compatible endpoint. It owns which model sits behind each alias and what that alias falls back to. Moving a class to another vendor means editing the YAML and restarting the gateway.
- **Local legs**: Ollama on the same box serves the mechanical classes and embeddings. Reranking goes straight to a dedicated Infinity reranker, not through the gateway.
- **Cloud legs**: OpenRouter serves judgment, brand copy and the cheap cloud escalation tier. Brand copy has one more rescue outside the gateway: a headless Claude Code call.
- **Usage ledger** (`ai_usage`, excerpted as `usage_ledger.py`): one SQLite file shared by every cron job and service. Each call is priced by the model that actually answered.
- **Policy guard** (`test_litellm_policy`, excerpted as `fallback_policy_guard.py`): tests that parse the live gateway config and fail when any forbidden fallback appears.
- **Observability**: the gateway sends metadata-only traces (model, tokens, latency, status, no prompt text) to Langfuse.

## Hard engineering decisions

### 1. Call sites declare a task class, not a vendor
**Decision.** Pipelines call `classify(...)`, `extract(...)`, `brand_copy(...)`. A frozen `TaskClass` table (alias, primary locality, timeout, `local_allowed`) defines 9 task classes. `resolve()` raises `UnknownTaskClass` for any name that isn't in the table.
**Why.** The earlier opt-in design never got adopted, so the policy had to come from defaults. Splitting the policy (client) from the vendor (gateway YAML) also made a fleet-wide provider change possible: one commit retired a cloud provider by pointing the existing aliases at new models, and no call site changed.
**Trade-off.** Two places hold policy, the Python table and the YAML, and they have to agree. Tests guard that coupling.

### 2. Brand copy fails closed, in both layers
**Decision.** `brand_copy` is `local_allowed=False`. Its gateway chain is cloud-only (Claude Haiku → Claude Sonnet → DeepSeek, all via OpenRouter). When the whole chain fails, the client hands the prompt to a headless Claude CLI call. If that fails or returns empty text, it raises `BrandCopyUnavailable`. No layer ever degrades to a local model.
**Why.** In live tests the small local model did not fail with gibberish. It wrote confident, well-formed screening answers that contradicted the job posting. That kind of text gets past a quick read, so a missed cover letter is the better outcome.
**Trade-off.** Brand copy has lower availability than internal work. Internal `judgment` takes the opposite rule: cloud first, then degrade to local, so internal work survives an outage.

### 3. Client timeouts sized above the gateway's retry-then-fallback time
**Decision.** Client timeouts for local-first classes are set above the **worst** failover latency ever measured, not the average. On the gateway side, `num_retries` was cut from 2 to 1 and every local leg got its own short `timeout`.
**Why.** A chaos script stopped the local model server and showed that "local down → cloud answers" was false as shipped. The gateway retried the dead local leg (with backoff) before it started the cloud fallback. That took slightly longer than `classify`'s client timeout, so the client raised `TimeoutError` just before the cloud answer arrived. Two settings on two sides interact here, and the code now documents that coupling next to the table.
**Trade-off.** One retry instead of two means a single transient hiccup on a healthy local server gets one second chance, not two. Longer client timeouts mean callers wait longer when everything is down.

### 4. Attribution comes from a response header, never the body
**Decision.** The backend that served a call is read from the gateway's `x-litellm-model-name` response header. If the header is missing, the backend is recorded as `unknown-backend`, never guessed. Cloud rows are logged under the resolved model id so the price table can cost them.
**Why.** On a router fallback the response body can carry the *alias*. A cloud-served call was logged as local and $0, so the local-share metric was wrong exactly when the local server was down. Rows priced under an alias or an unknown id also showed up as $0.
**Trade-off.** Unattributed rows sit in their own bucket and make the metrics look incomplete. That's on purpose: the metric admits uncertainty instead of making up a number.

### 5. A ledger that never raises and tolerates concurrent writers
**Decision.** The ledger is SQLite in WAL mode with a busy timeout and parameterised inserts. Every public function swallows its own errors and notes them to a side log. Prices come from a code table plus an optional `prices.json` overlay, so a new model can be priced without a code change.
**Why.** Many cron processes and long-running services write to one file at the same time, and a locked database or a tracking bug must never break a posting pipeline. Unknown models still get logged at $0 so their volume stays visible.
**Trade-off.** Failures are silent by design, so they need a separate check (the error log, file ownership on the WAL files). The ledger is an attribution tool, not a bill: it only sees instrumented calls.

### 6. Policy tests that read every fallback channel and reject ambiguous YAML
**Decision.** The guard parses the live config structurally with a loader that **rejects duplicate keys**. It merges all six fallback lookup points (three fallback keys × two settings sections), rejects a `"*"` wildcard key, and walks brand copy's fallbacks transitively. It also flags rescue legs with no bounded timeout and any task alias whose full chain can outlast the most patient caller.
**Why.** Each rule closes a hole found by an earlier version of the guard. A hand-rolled text parser was fooled by a decoy comment and by valid same-indent YAML. PyYAML, and the gateway's own loader, silently apply last-key-wins, so a duplicated `router_settings:` block would throw away routing rules in production. A `content_policy_fallbacks` entry could degrade a content-filtered cover letter to the local model with every older test still green.
**Trade-off.** The guard depends on PyYAML and tracks the gateway's fallback semantics by hand. A future gateway version that adds a new fallback channel needs a matching guard update.

## Results

- **66,947 rows in the shared AI usage ledger** (read-only query, 2026-11-11), from pipelines across the server writing to one SQLite file.
- **~78% AI spend cut on high-volume pipelines.**
- Qualitative: local-first classes keep answering through a cloud outage, and cloud-primary internal work degrades to local instead of failing. Brand copy either comes from a cloud model or raises. One commit retired a cloud provider fleet-wide by re-pointing aliases, with no call-site changes.

## Code excerpts

Sanitized excerpts copied from the private source and trimmed. Each file starts with a header that names the original module and what was removed.

| File | What to look at |
|---|---|
| [`excerpts/task_policy.py`](excerpts/task_policy.py) | The frozen `TaskClass` policy table, the timeout/failover coupling note, and the strict `resolve()`. |
| [`excerpts/router_client.py`](excerpts/router_client.py) | Header-based backend attribution, `classify` menu normalisation and cloud escalation, `extract` JSON validation, and `brand_copy`'s fail-closed contract. |
| [`excerpts/usage_ledger.py`](excerpts/usage_ledger.py) | The never-raise insert path, the WAL and busy-timeout connection, zero-code price overlay, and thinking-token accounting. |
| [`excerpts/fallback_policy_guard.py`](excerpts/fallback_policy_guard.py) | The duplicate-key-rejecting YAML loader, the six-channel fallback merge with the wildcard ban, the transitive brand-copy walk, and timeout budget checks. |
| [`excerpts/litellm-config.example.yaml`](excerpts/litellm-config.example.yaml) | Gateway policy: task aliases, per-leg timeouts and retries, and fallback chains (credentials removed). |
| [`excerpts/tests/`](excerpts/tests/) | pytest tests (AAA) for each excerpt, including planted-violation configs and a concurrent-writer ledger test. |

Run the excerpt tests (needs `pytest`; the guard tests also need `PyYAML` and are skipped without it):

```bash
python3 -m pytest excerpts -q
```

## Tech stack

- Python (standard library only in the router client and ledger: `urllib`, `sqlite3`, `json`, `dataclasses`)
- LiteLLM proxy (Docker Compose, loopback only)
- Ollama: `llama3.2:3b`, `bge-m3` embeddings, `qwen2.5vl` vision
- Infinity reranker
- OpenRouter: Claude Haiku / Sonnet, DeepSeek, Mistral Small
- Claude Code CLI (headless) as the brand-copy rescue
- SQLite (WAL) usage ledger
- Langfuse (metadata-only traces)
- PyYAML + pytest for policy guard tests

## Packaged kits

Packaged kits and guides for running AI automations are on our Gumroad store: [aaethon.gumroad.com](https://aaethon.gumroad.com/?utm_source=github&utm_medium=readme&utm_campaign=aethon-ai-router). Some are free.

## About

Built and operated by Muhammad H.M. Alvi, Founding AI Engineer, Aethon Automation Solutions. Contact: info@aethonautomation.com · https://github.com/mhmalvi

The full source is private. The files in this repository are sanitized excerpts of the production code.
