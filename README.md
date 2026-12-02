# quorate

Multi-model deliberation CLI — 6 frontier LLMs debate, then judge.

Named after [quorum sensing](https://www.nature.com/articles/s41467-023-37950-7): bacteria pool imperfect estimates to make better collective decisions. quorate does the same with language models.

## Status: dormant since 16 November 2026

Quorate is mothballed. Real use fell away after August 2026, no council was ever rated for decision value, and keeping every seat, the judge and the critic healthy kept costing maintenance time. Nothing has been deleted. The code, the published package, local installs, run logs and benchmark snapshots stay as they are, and Gemini 4 Argon stays in seat four as a trial.

While Quorate is dormant, the monthly seat benchmark does not run and the maintainer's agent skills no longer offer it, so it runs only when the maintainer asks for it by name. Reviving it takes minutes; the steps are in [model role governance](docs/model-role-governance.md#dormant-since-16-november-2026).

## Install

```bash
uvx quorate quick "Should I learn Rust?"
# or
pip install quorate
```

Within Propria, install through the local helper so the ordinary `quorate`
command enters the 1Password effector and can use subscription and API routes:

```bash
scripts/install-local.sh
```

## Models

The six council debaters (`resolved_council()` in `config.py`):

| Model | Provider (native → fallback) |
|-------|------------------------------|
| GPT-6.1 Sol | OpenAI Codex CLI → OpenAI API → OpenRouter |
| Claude Opus 5.5 | Claude CLI → Anthropic API → OpenRouter |
| Grok 4.7 | xAI API → OpenRouter |
| Gemini 4 Argon, trial since 16 November 2026 | Antigravity CLI → Google AI Studio → OpenRouter |
| GLM-5.3 | ZhiPu API → OpenRouter |
| DeepSeek V4 Pro | OpenRouter (DeepSeek) |

Judge: Claude Fable 5.2 (Claude CLI → Anthropic API → OpenRouter), with GPT-6.1 Sol through the Codex subscription as the cross-vendor fallback. Critic: Gemini 3.5 Flash (Antigravity CLI → Google AI Studio → OpenRouter), with Claude Opus 5.5 as its fallback.

Brainstorm mode uses the six council families plus Gemini 3.5 Flash and MiniMax M3. Claude Fable curates the resulting ideas but does not generate them.

Any seat is overridable via `CONSILIUM_MODEL_M1`…`M6`, `CONSILIUM_MODEL_JUDGE`, `CONSILIUM_MODEL_JUDGE_FALLBACK`, `CONSILIUM_MODEL_CRITIQUE`, and `CONSILIUM_MODEL_CRITIQUE_FALLBACK`.

`CONSILIUM_MODEL_M7` adds an optional seventh council seat. It has no default, so the council stays at six seats until a model passes the seventh-seat assay and enters a trial. The [Gemini seventh-seat candidate](docs/experiments/2026-10-29-gemini-seventh-seat-candidate.md) records the route gate and the locked admission rule.

Fireworks' exact US-only K3 router is implemented as an inactive candidate.
Selecting `accounts/fireworks/routers/kimi-k3-us` calls Fireworks directly and
requests its documented Priority serving tier for higher reliability. It fails
closed and never falls through to OpenRouter, Kimi, another Fireworks model, or
the Standard serving tier. It is restricted to a member seat and cannot be
selected as judge or critic. Its Priority contract passed the one-shot 3-of-3
canary on 30 July 2026, but the paired same-K3 assay then returned an invalid
run: the incumbent completed 20 of 20 cases while Fireworks completed 15 of 20
and truncated five. The route is not admitted, the unchanged assay must not be
rerun, and the Kimi Code membership route remains the default K3 seat.

## Usage

```bash
# Parallel queries — all models answer independently
quorate quick "What makes a good CLI?"

# Full deliberation — blind phase, debate, judge, critique
quorate council "Should we rewrite our backend in Rust?"

# Divergent ideation — eight lenses, cross-pollination, curated shortlist
quorate brainstorm "Ideas for a calmer personal knowledge archive"

# Adversarial stress-test
quorate redteam "Our launch plan for Q3"

# Assume failure, write past-tense narratives
quorate premortem "Migration to microservices"

# Binary FOR vs AGAINST debate
quorate oxford "AI will replace most knowledge work within 5 years"

# Open roundtable, no judge
quorate discuss "The future of open source"

# Synthetic roster health check; saves a dated local snapshot
quorate benchmark

# Auto-classify (no subcommand)
quorate "What's the best database for time-series data?"

# Read question from file
quorate council /path/to/prompt.txt

# Ground only Codex and Gemini in a sanitized workspace snapshot
quorate quick "Summarize the architecture" --local --workspace ./public-demo
```

### Agreement mode

```bash
quorate agree "Which format should we use?" --option JSON --option YAML --json
```

Opus, Fable, Neon, and Astra answer independently, then review anonymous answers in up to two
challenge rounds. The command stops at unanimous agreement among responding seats with quorum,
or reports the final split. Omit `--option` to let seats propose positions. Override the panel
with `--seats` (3–6 comma-separated model IDs or aliases `opus`, `fable`, `neon`, `astra`),
set `--max-rounds` to 1 or 2, or adjust the per-call `--timeout` (default 300 seconds).
It uses external subscription CLIs only, with no API fallback. Use only public, synthetic, or
deliberately sanitized inputs.

Each agree result carries a `run_id`. Use `quorate rate c|i|u|w|t` to mark a run as changed
(the decision), improved (without changing it), unchanged, worsened, or a test. This rates the
latest unrated agree run unless `--run` names one. `quorate rate` alone lists unrated runs and
the kill rule's verdict. Keep agree mode only if at least 3 of its first 8 real runs from
3 December 2026 through 2 March 2027 (Hong Kong time) are rated changed or improved, with 14 days
after the window closes to rate them.

### Council options

Council's ordinary deliberation controls remain available in local mode:

```bash
quorate council "question"                       # default: 1 debate round + critique (5-8 min)
quorate council "question" --fast                # skip debate + critique (~2-3 min)
quorate council "question" --deep                # 2 debate rounds (12-15 min)
quorate council "question" --persona ./founder.md  # all models answer as this principal (file path)
quorate council "question" --context banking-frame.md  # inject regulatory/domain context
quorate council "question" --local --workspace ./public-demo  # fixed two-seat local roster
quorate council "question" --json                # force JSON envelope (auto when piped)
quorate council "question" --no-divergence       # skip the blind divergence score
```

### Blind divergence

Every council scores how far apart the panel started. After the blind phase and before
the debate, one small call groups the opening claims by the position each argues, and the
index is the share of the panel outside the largest bloc: 0 when everyone opened in the
same place, higher as the panel splits. It is taken before the debate on purpose, because
once members have seen each other any convergence is partly the protocol's doing.

The point is the accumulation, not the single line. `quorate usage` reports the mean index
over the window and breaks it down by how you later rated each run, so the log answers a
question a single deliberation cannot: which shapes of question actually split a panel, and
are those the ones where convening it improved the decision. If the grouping comes back
unusable it is discarded rather than recorded, since a half-scored panel would move the
mean and read like real agreement. `--no-divergence` skips the call.

`--persona` takes a **file path** to a stakeholder profile, not an inline description — every
model then debates in that principal's first-person voice. `--context` is repeatable; each item
is read as a file if it exists, else treated as inline text. There is no `--rounds`, `--no-critic`,
or `--domain` flag: use `--fast`/`--deep` for round count, and put regulatory framing in the
question or a `--context` file. The presets (`redteam`, `premortem`, `oxford`, `discuss`) accept
only `--context` and `--json`; `brainstorm` also accepts those two flags, while `--persona`
is `council`/`quick` only.

### Local workspace mode

`quick`, `brainstorm`, and `council` accept `--local --workspace <directory>`.
Both flags are required. Local means workspace-grounded, not locally hosted:
Quorate still discloses the validated snapshot to two external subscription
services. Codex CLI and Gemini through Antigravity are the only seats, and the
local path never falls back to an API or another model family.

Quorate resolves the workspace, rejects overlap with
`QUORATE_PROTECTED_ROOTS`, rejects symbolic links and sensitive-looking
credential files, and builds a bounded UTF-8 text snapshot. It then runs both
clients from isolated temporary directories; neither receives the workspace
path or direct filesystem access. With two seats, strict-majority quorum means
both must succeed.

Use a narrower directory when the 200-file, 64 KiB-per-file, or 128 KiB
aggregate text limit is exceeded. Generated, dependency, cache, and binary
contents are excluded. See [the local-mode design and acceptance
criteria](docs/local-mode-design.md).

## Data boundary

Quorate sends the question, context, and persona to multiple external model providers. Treat
every input as an external disclosure. Do not submit credentials, personal data, confidential
client material, private communications, or proprietary source text. Removing names alone is
not sufficient sanitization. Persona files should be public, synthetic, or deliberately
sanitized.

Set `QUORATE_PROTECTED_ROOTS` to an OS-path-separator-delimited list of local directories that
must never be read as Quorate inputs:

```bash
export QUORATE_PROTECTED_ROOTS="$HOME/private-client:$HOME/private-personal"
```

Question, context, and persona files beneath those roots are rejected, including symlinks that
resolve into them. This is a guardrail for known directories; it cannot classify inline text or
prove that a copied file has been safely sanitized.

The same disclosure boundary applies to `--local`. A workspace must be public,
synthetic, or deliberately sanitized before it is selected; the snapshot
guardrails do not classify proprietary source code or personal data.

## API Keys

quorate routes through native provider APIs first, falling back to OpenRouter:

```bash
export GOOGLE_API_KEY="..."           # Gemini (Google AI Studio)
export XAI_API_KEY="..."              # Grok (xAI)
export ZHIPU_API_KEY="..."            # GLM (ZhiPu native)
export ANTHROPIC_API_KEY="..."        # Claude (fallback if no claude CLI)
export OPENAI_API_KEY="..."           # GPT (fallback if no Codex CLI)
export OPENROUTER_API_KEY="..."       # DeepSeek and API fallback routes
export KIMI_CODE_API_KEY="..."        # K3 through the documented membership API
export QUORATE_OPENROUTER_KEY="..."   # Dedicated OpenRouter key (takes priority)
export FIREWORKS_API_KEY="..."        # Optional Fireworks US K3 candidate
export QUORATE_FIREWORKS_KEY="..."    # Dedicated Fireworks key (takes priority)
```

GPT-6.1 Sol uses [Codex CLI](https://github.com/openai/codex) (`codex exec`), Claude uses `claude --print`, and Gemini uses Antigravity (`agy --print`). K3 prefers Kimi's documented membership API with Quorate's real `User-Agent`; the official Kimi Code CLI is available only for a human-run interactive terminal. Headless and scheduled runs fail closed when `KIMI_CODE_API_KEY` is absent instead of simulating interactive use. The dormant Fireworks candidate likewise requires a key and accepts only `accounts/fireworks/routers/kimi-k3-us` through Chat Completions. These routes use their respective subscriptions at zero marginal cost except Fireworks, which is metered. Each subscription CLI receives an allowlisted environment without unrelated provider credentials and runs from a temporary workspace; Claude has no tools, Codex is read-only, and Antigravity uses sandboxed plan mode. GPT, Claude, and Gemini can fall back to a direct API and then OpenRouter. Telemetry records the model and route actually used, and subscription-backed calls are not priced as API usage.

The [subscription CLI isolation audit](docs/experiments/2026-07-17-subscription-cli-isolation.md)
records the ambient-authority finding, containment changes, and live route verification.

Scripted runs require a strict majority of configured seats. Quick mode therefore needs four of seven successful responses, council needs four of six in its blind phase, and brainstorm needs five of eight independent generators. A degraded run returns a non-zero JSON error envelope containing the partial responses and safe route diagnostics such as `http_404`, `timeout`, or `no_credentials`; provider prose and secrets are never copied into diagnostics.

## Roster review policy

The [model role governance policy](docs/model-role-governance.md) defines the admission lifecycle,
review and removal triggers, data boundary, and subscription-renewal gate. Admission is scoped to
one role, route, and harness; a Quorate pass never approves a model for coding or autonomous work.

`quorate benchmark` runs three fixed synthetic canaries across every primary production role,
including the critic, for route availability,
strict structured output, and simple deterministic reasoning. It stores no response
text. Dated snapshots under `~/.local/state/quorate/benchmarks/` contain only the
route used, latency, pass state, safe diagnostics, token usage, and estimated
cost. `--timeout` is the requested per-route limit; thinking models receive at
least 180 seconds.

Treat Artificial Analysis as the broad screening layer for intelligence, cost,
speed, and provider performance. Cross-check material changes against a task-specific
source such as Epoch AI, Arena, or SWE-bench, then require agreement with the local
canaries before changing a seat. One failed seat is tolerated when every canary still
has a strict-majority quorum. Quorate never edits its own roster from benchmark output.

`quorate usage --days 30` summarizes the response-free run log by model, route,
reachability, mean and p95 latency, and estimated API cost. Its separate model-usage rows
attribute reachability, latency, safe diagnostics, calls, tokens, and estimated cost to
the route, including council debate, brainstorm cross-pollination, and benchmark calls.
The `natural_model_usage` view excludes benchmark records so synthetic passes cannot mask
operational failures during a trial.
It writes a dated snapshot under
`~/.local/state/quorate/usage/`. The monthly roster job records this snapshot without invoking
another model. Interactive councils ask for categorical alignment, decision-value, and K3-effect
ratings while retaining no question, response, rationale, or free-text note. Usage snapshots
aggregate those signals by judge so membership value and the Fable–GPT divergence can be reviewed
from natural use rather than another synthetic assay.

Material role changes also receive a durable experiment note. See the
[2026-07-16 judge role selection](docs/experiments/2026-07-16-judge-role-selection.md)
for the evidence behind the Fable judge architecture, the
[2026-07-17 Fable versus GPT judge assay](docs/experiments/2026-07-17-fable-vs-gpt-judge-assay.md)
for the direct retention test, the
[2026-07-17 K3 versus K2.6 council-seat evaluation](docs/experiments/2026-07-17-k3-vs-k2.6-council-seat.md)
for the Kimi-seat replacement, the
[2026-07-17 K3 downstream synthesis replay](docs/experiments/2026-07-17-k3-downstream-replay.md)
for the deliberately inconclusive downstream follow-up, and the
[2026-07-17 Kimi subscription terms review](docs/experiments/2026-07-17-kimi-subscription-terms.md)
for the membership boundary and API-route decision, the
[2026-07-29 Fireworks US K3 route candidate](docs/experiments/2026-07-29-fireworks-us-k3-route-candidate.md)
for the dormant direct-route contract and predeclared admission gate, the
[2026-07-16 DeepSeek seat selection](docs/experiments/2026-07-16-deepseek-seat-selection.md)
for the evidence behind the sixth council seat, the
[2026-10-29 Gemini seventh-seat candidate](docs/experiments/2026-10-29-gemini-seventh-seat-candidate.md)
for the route gate, the Google thinking-budget fix, and the predeclared seventh-seat assay, and the
[2026-07-16 brainstorm mode validation](docs/experiments/2026-07-16-brainstorm-mode.md)
for the divergent ideation architecture.

Within Propria, `scripts/monthly-benchmark.sh` is the non-interactive runner.
It loads the locally resolved credential environment, uses subscription routes first,
and records the rolling usage snapshot. It fails before any provider call if the
headless Kimi credential is absent. If the Fireworks trial override is selected, it
also requires the dedicated key and verifies that K3 itself passes all three canaries
through `fireworks-us` without diagnostics and with the attested Priority request
contract. A selected candidate that is absent from the report fails closed. The
runner otherwise stays silent when the roster is healthy. The corresponding LaunchAgent runs at
09:00 on the first day of each month and writes only degraded or failed output to
`~/logs/quorate-monthly-benchmark.log`. It has been paused since 16 November 2026 while Quorate
is dormant.

## How it works

**Quick mode**: Fan out the question to all models in parallel. Collect and display.

**Brainstorm mode**: Eight model families generate through distinct lenses without seeing one another, cross-pollinate once with a neighboring model, then Claude Fable clusters duplicates and returns six ideas plus one wildcard.

**Council mode**:
1. **Blind phase** — all models stake positions independently (prevents anchoring)
2. **Debate** — sequential rounds with a rotating challenger who must dissent
3. **Judge** — Claude Fable synthesizes competing arguments into a recommendation
4. **Critique** — Gemini reviews the judge's synthesis for blind spots

**Presets** (redteam, premortem, oxford, discuss) are council with preset system prompts and flags. No separate code paths.

## License

MIT
