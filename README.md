# HDA Agent — Hypothesis Discovery via Multi-Agent Adversarial Critique

A multi-agent LLM system that, given a hard decision question, generates **the questions you should be asking yourself** about your own tentative answer — by enumerating ways the answer could fail.

The system is built around a value-exchange model called CRF (Closed Relationship Flow), a catalog of 38 reusable failure patterns called Columbus Eggs, and a multi-week orchestration loop that alternates synthesis (Path A) and adversarial critique (Path B) until either an answer is structurally robust or its failure cases are exhausted.

## What it does (in one paragraph)

You hand the system a question — something of the form *"How do I get X from Y, given that I can offer Z?"* The orchestrator first builds a CRF (a four-field structure: who is the subject, who is the counterpart, what is offered, what is gained), then runs a multi-week loop. Each week, **Path A** (a synthesizer agent) proposes a refined answer; **Path B** (four critique subagents, each looking at a different failure dimension) tries to break it by enumerating concrete cases where the proposed exchange would not hold. If Path B finds breakages, the orchestrator either rewrites the CRF or escalates into **Phase 6** — a bridged-case discovery mode where supervisor and actor agents search for the structural change that would make the exchange work. A semantic-validation layer (Eggs #37 and #38) runs on every LLM output to catch motif-based hallucinations before they propagate. The run terminates when the exchange is established or its breakage frontier is exhausted, and an essence summarizer produces a middle-school-readable distillation.

## Why this design

Three constraints shaped the architecture:

1. **A single LLM proposing-and-critiquing itself drifts toward consensus.** The synthesizer and critics are deliberately separate agents with separate system prompts and separate failure modes. They cannot quote each other's reasoning directly — they can only see structured intermediate artifacts.

2. **Motif-matching is the dominant LLM failure here.** When asked "is this Egg #28?", a model will reliably hallucinate yes because the topic shares surface motifs with the egg description. The meaning-check layer forces every binding through a discriminator that asks: *"if you removed this egg, would the case still hold for a different reason?"* If yes, the binding is rejected.

3. **The interesting answers live in the bridged cases, not the principle statements.** Most LLM "deep thinking" outputs are plausible-sounding principles that don't actually constrain anything. The output that has predictive value is *"here is a specific case where your answer fails, and here is the structural reason."* The orchestrator is optimized to produce those.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│ Stage 1: Initial CRF construction                                   │
│  ContextConstrainer (3 questions) → build_initial_crf                │
│   → CRFRefiner (interactive iteration until subject/counterpart/    │
│     offer/gain are concrete)                                        │
└──────────────────────────┬──────────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│ Stage 2: Main loop (up to 3 weeks)                                  │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐           │
│  │ HDAResponder │ →  │ Path A:      │ +  │ Path B:      │           │
│  │ (frames the  │    │ Synthesizer  │    │ 4 critique   │           │
│  │  question)   │    │ Agent        │    │ subagents    │           │
│  └──────────────┘    └──────────────┘    └──────────────┘           │
│                              │                   │                  │
│                              ▼                   ▼                  │
│                       ViewpointEnumerator (Egg binding)             │
│                              │                                      │
│                              ▼                                      │
│                       CRFRewriter (rewrite if needed)               │
│                              │                                      │
│                              ▼                                      │
│                       EquivalenceEvaluator                          │
│                              │                                      │
│              ┌───────────────┴───────────────┐                      │
│              ▼ established                   ▼ not established      │
│           terminate                Phase 6: bridged-case discovery  │
│                                    (supervisor + actor agents       │
│                                    propose structural changes)      │
└──────────────────────────┬──────────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│ Stage 3: Essence extraction                                         │
│  Summarizer.extract_essence → middle-school-readable distillation   │
│  → outputs/output_<timestamp>.json                                  │
└─────────────────────────────────────────────────────────────────────┘
```

Throughout, every LLM call is wrapped by the **meaning-check layer** (`meaning_checker.py`, implementing Columbus Eggs #37 and #38). #37 catches motif-only bindings (the output uses the right words but the structural claim is wrong); #38 catches viewpoint substitution (the output answers a slightly different question than the one asked). On failure, the call is regenerated up to N times before being passed through with a flag.

## File map

| File | Role |
|---|---|
| `minimal_brushup.py` | Orchestrator. Stage 1–3 control flow, CLI entry, model-profile management, all per-stage agent definitions. The largest file by design — keeping the orchestration in one place makes the per-week state machine readable. |
| `brain_b.py` | Path B core. Defines the four critique subagents and their per-week coordination. |
| `brain_b_step2.py` | Evaluator agent (a fifth, late-binding critic that checks Path B's own output for category errors). |
| `brain_b_step4.py` | CompletionSimulator + ResolvedQuestionGenerator (Phase 6 mode). Produces target-case rewrites when the main loop can't reach equivalence. |
| `meaning_checker.py` | Eggs #37/#38 validators. Wraps every LLM call; on failure, regenerates with feedback. |
| `instrumentation.py` | Token-usage logging and per-agent attribution. Writes JSONL traces for cost analysis. |
| `knowledge/knowledge_v10_6.md` | The Columbus Eggs catalog (38 numbered patterns with examples). The conceptual core — most agent system prompts inject snippets of this. |
| `egg_metadata.yaml`, `egg_catalog.json` | Machine-readable Egg index used by ViewpointEnumerator for binding. |

## How to run

```bash
# Install
python -m venv venv
venv/Scripts/activate     # or: source venv/bin/activate
pip install -r requirements.txt

# Configure
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# Interactive mode (will ask the 3 CRF questions on stdin):
python minimal_brushup.py --model-profile light

# Non-interactive mode (CRF passed as JSON):
python minimal_brushup.py \
  --topic "How do I get X from Y, given I can offer Z?" \
  --reuse-constraints-json '{"subject_and_counterpart":"...","what_to_offer":"...","what_to_gain":"..."}' \
  --model-profile light \
  --test-mode prod
```

Model profiles: `test` (Haiku 4.5, fastest, for smoke runs), `light` (Sonnet 4.6, default for advisory use), `full` (Opus 4.8, deep runs). A typical `light` run takes 6–12 minutes; a `full` run takes 15–30 minutes. Cost per run scales with profile.

Test modes: `smoke` (skip meaning-checker and Phase 6, minutes-not-tens-of-minutes), `structure` (skip meaning-checker but run Phase 6 in full), `prod` (everything on).

Useful flags:
- `--weeks N`: cap the main loop at N weeks (default 3).
- `--phase6-max-attempts N`: cap Phase 6 retries per case (default 3, set 1 for quick runs).
- `--no-phase6`: disable bridged-case discovery.
- `--inject-knowledge`: inject the full Egg catalog into more agent prompts (raises cost; default OFF because Stage A prompts already cover most Egg context).
- `--cheap-hda`: run only the HDA Responder on Haiku (saves ~$3-4/run on full profile).

## Output

Every run produces `outputs/output_<timestamp>_<profile>_eggs_<version>_<topic-slug>.json` with:

- `topic`, `constraints`, `initial_crf`, `final_crf`, `final_crf_source`
- `weeks`: per-week Path A / Path B / Phase 6 traces
- `final_status`: `established` (Path A and Path B agreed an exchange holds) or `exhausted` (breakage frontier mapped but no equivalence reached — often the more informative result)
- `sub_issues`: every concrete case Path B / Phase 6 surfaced, with `target_case`, `reason`, `missing`
- `failure_recast_groups`: the bridged-case payload — clusters of failure cases with proposed CRF rewrites that would address them
- `essence`: middle-school-readable summary (`title_1line`, `before_after`, `key_finding`, `essence`)
- `agent_versions`: pinned version string for every agent type in the run, for reproducibility
- `phase7_log`: meaning-check audit trail

The `failure_recast_groups` block is usually the most useful output for downstream decision-making — it's the part where the system found cases the original framing missed and proposed structural changes to handle them.

## Tech stack

- Python 3.12
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) (Claude Sonnet 4.6 / Opus 4.8 / Haiku 4.5)
- Structured output via JSON Schema (model is forced to call a `StructuredOutput` tool; the SDK validates and retries on mismatch)
- `ThreadPoolExecutor` for parallel sub-agent calls within a week
- `dotenv` for API key management; `pyyaml` for Egg catalog
- No web framework, no DB — the orchestrator is a single Python process writing JSON to disk

## Design notes that aren't obvious from the code

- **Version strings are pinned per agent and recorded in the output JSON.** When an agent's prompt changes, the version string changes. This is the discipline that lets a six-month-old run be interpretable today.
- **The meaning-check log is separate from the run log.** Every meaning-check attempt (pass or fail, with regeneration trace) is written to `meaning_check_log_*.jsonl`. This is the file you read when you suspect the framework is wrong about an Egg binding.
- **Phase 6 mode B vs mode C.** Mode B takes a single target case and runs supervisor/actor to find structural fixes. Mode C runs supervisor/actor in parallel across all unestablished cases. Both are visible in `phase7_log` with mode tags.
- **`final_status: exhausted` is the common case for hard questions and is not a failure.** The point of the system is to map the breakage frontier, not to reach a tidy answer. The user's downstream judgment uses `failure_recast_groups` to decide which broken cases their actual situation matches.

## License

MIT (see [LICENSE](./LICENSE)).

---

## 日本語版（簡略）

CRF（Closed Relationship Flow）と Columbus Eggs（38 個の汎用失敗パターン）を軸に、ある問いに対する暫定解の **死に方** を構造的に列挙するマルチエージェント LLM システムです。

**特徴**：
- Path A（合成）と Path B（4 種の批判視点）を分離し、単一 LLM の自己一致による収束ドリフトを防ぐ。
- Phase 6（bridged-case discovery）で、等価成立しないケースに対して構造的書き換え案を生成。
- 意味チェッカー（卵 #37 + #38）が全 LLM 出力に対し、動機・モチーフだけの偽 binding を検出し再生成させる。
- 結果は `failure_recast_groups`（崩れたケースと書き換え案）と `essence`（中学生に読める要約）の両方で出力。

**実行**：上記 "How to run" セクション参照。`--model-profile light` で実用域、`prod` で全層 ON、`smoke` で 1-2 分の動作確認。

**典型的な使い方**：意思決定の前に「自分の暫定解が崩れる場所」を構造的に並べたいとき。`final_status: exhausted`（断言には届かなかった）が普通の結果で、価値は `failure_recast_groups` の中身にあります。
