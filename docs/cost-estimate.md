# Cost estimate and model verification

> WARNING (2026-11-22): at the free-tier limits in base.yaml (200K agent tokens per day) the dev baseline alone needs about 104 days, and one ARC run (about 330K tokens) exceeds a day's cap. Whether to pay for a higher tier or scale the study down is an OPEN team decision: decisions.md D82. Do not start a live dev-topic step before it is made.

Looked up 2026-11-21 from official docs. Token counts per run are my assumptions (no ARC run has been executed); prices and limits are from the sources below.

## Verified facts

| Item | Value | Source (fetched 2026-11-21) |
|---|---|---|
| Groq Llama 3.3 70B id | `llama-3.3-70b-versatile`, 131,072 ctx, 32,768 max out | https://console.groq.com/docs/models |
| Groq deprecation | Listed as deprecated, shutdown 2026-08-16 (notice 2026-06-17), for free and developer tiers; enterprise committed-spend exempt. Suggested replacements `openai/gpt-oss-120b`, `qwen/qwen3.6-27b` | https://console.groq.com/docs/deprecations |
| Llama 3.3 70B training cutoff | December 2023 (Meta model card; Google Vertex AI doc). Groq does not state a cutoff | https://docs.api.nvidia.com/nim/re/reference/meta-llama-3_3-70b-instruct, https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/llama/llama3-3 |
| Llama 3.3 70B Groq price | Not found on Groq's official pages (models page shows "ContactSales"). Third-party listings say $0.59 in / $0.79 out per MTok: unverified | https://console.groq.com/docs/models (official), third-party only otherwise |
| Alternative: `openai/gpt-oss-120b` on Groq | $0.15 in / $0.075 cached in / $0.60 out per MTok; 131,072 ctx; 65,536 max out | https://console.groq.com/docs/model/openai/gpt-oss-120b |
| gpt-oss-120b cutoff | June 2024 (model card, OpenAI model page lists Jun 01, 2024) | https://openai.com/index/gpt-oss-model-card, https://developers.openai.com/api/docs/models/gpt-oss-120b |
| Groq rate limits | Page lists per-model limits for a "Developer plan" base. `llama-3.3-70b-versatile` is not in the table. Example rows: `openai/gpt-oss-120b` 30 RPM, 1K RPD, 8K TPM, 200K TPD. Exact limits for our org are only on the logged-in console limits page: unverified | https://console.groq.com/docs/rate-limits |
| Judge model id | `claude-haiku-5-5` exists (alias = pinned id). 1M ctx, 128K out. Cutoff Jun 2026 (irrelevant for a judge) | https://platform.claude.com/docs/en/about-claude/models/overview |
| Haiku 5.5 price | $0.10 in / $0.50 out per MTok for prompts up to 100K tokens; $0.50 / $2.50 above 100K. Batch API 50% off. Adaptive thinking on by default (thinking tokens bill as output) | https://platform.claude.com/docs/en/about-claude/pricing |
| Anthropic rate limits | Tiers Start/Build/Scale; numbers are on the logged-in limits page: unverified | https://platform.claude.com/docs/en/about-claude/pricing (links to api/rate-limits) |

## Findings that affect the design

1. The default agent model in CLAUDE.md, `llama-3.3-70b-versatile`, is deprecated with shutdown 2026-08-16, i.e. it should already be gone for free and developer accounts. Verify with a live call in Task 2 Step 1. If it is gone, the agent model must change; candidate `openai/gpt-oss-120b` (cutoff June 2024). The config rule "cutoff at least 3 months before T" then gives T >= 2024-09-01 plus margin; D6's T=2025-08-01 satisfies it (14 months). The model-knowledge leak guard (quiz) matters more with a mid-2024 cutoff because gpt-oss was released 2025-08-05, after T; its post-T knowledge is the question, not its release date. Needs a team decision (logged as an implementer call in decisions.md).
2. gpt-oss is a reasoning model: output tokens include hidden reasoning, so my output estimate carries a 2x factor.

## Assumptions (per run, stages 1-8 only)

- ARC run (A, C; B was dropped, D92): about 250K input and 40K output tokens, then x2 on output for reasoning = 80K. Basis: 8 stages with 15-25 chat calls, the stage 5 screening and stage 6 extraction reading around 40-100 abstracts per query set.
- S run: 30K in, 3K out (6K with reasoning).
- Judge per run: 10 gaps x one array call over 20 candidates (D7), about 8K in and 1K out each = 80K in, 10K out, plus thinking overhead, so 80K in / 20K out.
- Run counts: 25 topics x 3 seeds = 75 per system per configuration. S and A run once (75 each; B dropped, D92). C runs once per round, up to 5 rounds (375), plus noise repeats on dev (3 x 10 topics x 3 seeds = 90, counted as C-type). Realistic total about 75 + 75 + 375 + 90 = 615 runs, of which 540 are ARC runs. Hard upper bound if every system re-ran every round: 4 x 25 x 3 x 5 = 1,500 runs (1,125 ARC).
- No allowance for retries, or for the integrity phase (stages 9-23), which is much larger and is not estimated here.

## Totals

| Case | Runs | Agent tokens (in / out) | Judge tokens (in / out) |
|---|---|---|---|
| Realistic | 690 (615 ARC, 75 S) | 615 x 250K + 75 x 30K = 156M in; 615 x 80K + 75 x 6K = 49.7M out | 690 x 80K = 55M in; 690 x 20K = 13.8M out |
| Upper bound | 1,500 (1,125 ARC, 375 S) | 293M in; 91M out | 120M in; 30M out |

| Case | Agent on gpt-oss-120b ($0.15/$0.60) | Agent on Llama 3.3 70B (unverified $0.59/$0.79) | Judge Haiku 5.5 ($0.10/$0.50) | Judge if batched (50%) |
|---|---|---|---|---|
| Realistic | 156 x 0.15 + 49.7 x 0.60 = $53 | 156 x 0.59 + 49.7 x 0.79 = $131 | 55 x 0.10 + 13.8 x 0.50 = $12.4 | $6.2 |
| Upper bound | 293 x 0.15 + 91 x 0.60 = $99 | 293 x 0.59 + 91 x 0.79 = $245 | 120 x 0.10 + 30 x 0.50 = $27 | $13.5 |

Plan for roughly $65 realistic and $130 upper bound in total with gpt-oss-120b and Haiku 5.5; add 30 percent contingency, so a spend cap of about $100 (realistic) to $170 (upper) across the study. Judge cost is small. Anthropic credits are not the constraint at these numbers; Groq throughput is.

## Is a paid Groq tier required? Yes (most likely)

The only per-model limits Groq publishes for gpt-oss-120b on the developer plan base are 8K TPM and 200K TPD. The realistic plan needs about 206M agent tokens: at 200K tokens/day that is over 1,000 days, and even at 8K TPM nonstop it is about 17 days with no daily cap. Run counts also need requests per day well beyond 1K RPD. The free and developer base limits are therefore insufficient by orders of magnitude. We need Groq's higher or enterprise limits (the limits page says enterprise limits are by contact), or a different host. I could not read the account-specific limits (login required), so the exact needed tier is unverified. Action for Task 2: check the console limits page and request a raise before any real run; the dry run (5 topics) is the budget probe. Also unverified: whether `llama-3.3-70b-versatile` is still callable at all.

## Secondary metrics (Task 9, D35)

- false_gap_rate: one extra array judge call per gap (top 20 pre-T papers), about the same as the main score: 8K in / 1K out per gap.
- specificity: at most 3 other topics per gap, stopping at the first hit, so at most 3 array judge calls per gap (24K in / 3K out). With both metrics on every run the judge cost is at most about 5x the main-score judge cost above (realistic about $62, or $31 batched); computing them on a subset of runs keeps it lower.

## Local model: qwen3:8b on Ollama (Task 22, decisions.md D85)

Measured by the controller's spike on an Apple M4 with 16 GB RAM, thinking off: generation about 18.5 tokens/s plain and 15.2 tokens/s with a JSON schema; prompt processing about 110-230 tokens/s; a ~4800-token prompt took ~76 s end to end; about 5.7 GB resident. No ARC run has been made on it, so everything below is arithmetic on those numbers.

USD budgets are meaningless here: the cost is 0.0 and the spend caps never trigger. The real limit is the wall clock, and nothing in code stops a run on time yet.

Assumption: one ARC run is about 330K tokens (above), but how it splits between prompt and generated tokens is unknown for qwen3 with thinking off. The range below takes 290K prompt / 40K generated at the fast end and 250K / 80K at the slow end, and assumes no prompt caching across calls.

| Item | Fast end | Slow end |
|---|---|---|
| One ARC run (stages 1-8) | 290K / 230 + 40K / 18.5 = about 57 min | 250K / 110 + 80K / 18.5 = about 1.8 h |
| One S run (30K in, 3K out, schema) | 30K / 230 + 3K / 15.2 = about 5.5 min | 30K / 110 + 3K / 15.2 = about 8 min |
| Dev baseline (60 ARC + 30 S) | about 2.5 days | about 4.8 days |
| Realistic study (615 ARC + 75 S) | about 25 days | about 47 days |
| Upper bound (1,125 ARC + 375 S) | about 46 days | about 88 days |

All of it nonstop, one request at a time, laptop awake and on power. That is far faster than the free Groq tier (over 1,000 days, D82) but still weeks: SnapshotTooOld (60 days, D74) and ARC's ~90-day lesson expiry are within reach of the slow end.

Context caveat (D88): `ollama.num_ctx` is 16384. Ollama would silently truncate a longer prompt, so the navigator fails closed instead: PromptTooLong before sending, PromptTruncated when the counts reach the ceiling, and a failed ARC stage. S's default caps (60 papers, 1,200-character abstracts, about 26,600 estimated tokens) do not fit; about 25 papers at 800 characters do (about 7,800 tokens, runbook section 1a). The context needs of ARC stages 5-8 are UNMEASURED. A real dry run on a dry topic will show how often PromptTooLong fires. If it fires often, the study needs num_ctx 32768 (about 4.8 GB of KV cache on top of about 5 GB of weights, an estimate, too tight next to Docker on 16 GB) or smaller per-call inputs. A smaller S prompt also makes S's runs shorter than the table above assumes (30K prompt tokens).

ARC's reply reserve (D89): ARC sends max_tokens on every call (4096 by default, larger for some calls, for example 8192), and the pre-check reserves it. At num_ctx 16384, ARC prompts can therefore be at most about 12,288 estimated tokens (about 8,192 for 8192-token calls). Stage 5 screening and stage 6 extraction over 40-100 abstracts may not fit. The dry run prints the largest estimated and actual prompt per stage. Settle num_ctx from those numbers before the loop: changing it later changes the scientific config hash and is a protocol deviation.
