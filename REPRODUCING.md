# Reproducing VeyraBench Results

This guide walks a third party through the complete process of reproducing the VeyraBench benchmark experiments from scratch, without prior context.

## Table of Contents

1. [Environment Setup](#environment-setup)
2. [Configuration](#configuration)
3. [Determinism Verification](#determinism-verification)
4. [Running Experiments](#running-experiments)
5. [Scoring and Analysis](#scoring-and-analysis)
6. [Interpreting Exp 2 Cross-Rung Results Correctly](#interpreting-exp-2-cross-rung-results-correctly)
7. [Cost and Time Expectations](#cost-and-time-expectations)
8. [Troubleshooting and FAQ](#troubleshooting-and-faq)

## Environment Setup

### Python Version

VeyraBench requires Python 3.12 or later.

```bash
python --version
# Python 3.12.x
```

### Install Dependencies

Clone or download the repository, then install pinned dependencies:

```bash
cd veyrabench
pip install -r requirements.txt
```

This installs:
- `openai==2.45.0` — OpenAI SDK (used for all provider API calls, including Anthropic and Gemini via compatible endpoints)
- `pandas==3.0.3` — data analysis and CSV output
- `tiktoken==0.13.0` — real BPE tokenization (o200k_base encoding, standardized cross-provider proxy)

Verify installation:

```bash
python -c "import openai, pandas, tiktoken; print('All dependencies installed.')"
```

## Configuration

### 1. Create config.json from template

```bash
cp config.example.json config.json
```

### 2. Fill in API endpoints

Open `config.json` in a text editor. Replace every `YOUR-...-HOST` placeholder with your real infrastructure:

#### For Anthropic models (Sonnet 5, Claude Haiku)

Locate the `"sonnet-5"` and `"claude-haiku"` entries. Replace:
```
"base_url": "https://YOUR-ANTHROPIC-GATEWAY-HOST/anthropic/v1"
```

with your actual Anthropic-compatible gateway endpoint (e.g., if you run your own proxy at `gateway.internal:8080`, use `https://gateway.internal:8080/anthropic/v1`).

#### For Gemini Flash (OpenAI-compatible)

Locate the `"gemini-flash"` entry. Replace:
```
"base_url": "https://YOUR-OPENAI-COMPATIBLE-GATEWAY-HOST/v1"
```

with your actual OpenAI-compatible endpoint hosting Gemini (typically a vendor-provided proxy URL).

#### For Qwen models (Local Ollama/LM Studio)

Locate the `"qwen-27b"` and `"qwen-35b"` entries. Replace:
```
"base_url": "http://YOUR-OLLAMA-HOST:11434/v1"
```

If you run Ollama locally on the same machine, this is typically `http://localhost:11434/v1`. If remote, substitute the actual hostname/IP and port.

### 3. Set environment variables for API keys

All models use API keys supplied via environment variables (never hardcoded):

```bash
export AI_GATEWAY_API_KEY="your-gateway-api-key-here"
export OLLAMA_API_KEY="your-ollama-api-key-here"  # if Ollama requires authentication
```

If you are using a custom API key field for a specific model (not recommended; use env vars instead), you can set `api_key` directly in the model's `config.json` entry (overrides `api_key_env`). **Never commit API keys to version control.**

### 4. Verify model IDs (optional)

The `config.json` template includes standard model IDs:
- `"claude-sonnet-5"` for Sonnet 5
- `"claude-haiku-4-5"` for Claude Haiku
- `"gemini-3.5-flash"` for Gemini Flash 3.5
- `"qwen_27b"` and `"qwen_35b"` for Qwen models via Ollama

Confirm these match your provider's actual model identifier. If uncertain, consult your provider's documentation or try a test request to see the error message with the correct ID.

### 5. Quick connectivity check (no billing)

```bash
python benchmark.py diagcache --model sonnet-5
```

This read-only command tests API connectivity and cache availability for one model without generating any billable output. If it succeeds, your config is correct. If it fails, the error message will indicate the problem (e.g., invalid endpoint, expired key, model not found).

## Determinism Verification

The corpus and case generation are fully deterministic from a fixed seed (42). You can verify this by regenerating the corpus twice and comparing outputs byte-for-byte.

### Generate the corpus

```bash
python benchmark.py gen
```

This creates (or overwrites):
- `cases/exp1_cases.jsonl` — 960 Exp 1 test cases (6 N-levels × 20 trials × 4 formats × 2 placements)
- `cases/exp2_cases.jsonl` — 2,640 Exp 2 test-question cases total: 1,440 main-set questions (6 rungs × 4 formats × 60 q) plus 1,200 anchor-set questions (20 fixed questions × 3 probe types × 5 non-2k rungs × 4 formats)
- `book/markdown.txt`, `book/plain.txt`, `book/prose.txt`, `book/table.txt` — content-identical corpus in four formats
- `book/meta.json` — entity count, per-format token counts, answer key

### Verify determinism (optional but recommended)

Regenerate the corpus a second time and verify byte-for-byte identity:

```bash
# First, back up the original
mkdir /tmp/veyrabench_backup
cp -r cases book /tmp/veyrabench_backup/

# Regenerate
python benchmark.py gen

# Compare
diff -r /tmp/veyrabench_backup/cases cases
diff -r /tmp/veyrabench_backup/book book

# Or use md5sum for a quick fingerprint
find cases book -type f -exec md5sum {} \; | sort > /tmp/hashes_new.txt
# (restore from backup, run gen again, re-hash)
```

If all files are byte-identical, the corpus is deterministic and you have a reproducible reference point.

## Running Experiments

### 1. Smoke test (recommended before full run)

Always run a small, cheap test first to verify setup and catch any API errors:

```bash
python benchmark.py run --exp 1 --model sonnet-5 --limit 5
```

This runs 5 Exp 1 cases (instead of 960) for Sonnet 5 and writes output to `results/raw_exp1_sonnet-5.jsonl`. Review the responses for sanity — each should be a short essay with the task instructions visible in either the system prompt or the user turn.

If this succeeds, test Exp 2:

```bash
python benchmark.py run --exp 2 --model sonnet-5 --rungs 2k --limit 5
```

This runs 5 Exp 2 cases at the smallest context rung (2k tokens). Again, review responses for coherence.

### 2. Run full experiments

Once smoke tests pass, run the full experiments. Expect several thousand API calls per model for Exp 2 (see "Cost and Time Expectations" below).

#### Experiment 1 (960 calls/model)

```bash
python benchmark.py run --exp 1 --model sonnet-5
python benchmark.py run --exp 1 --model claude-haiku
python benchmark.py run --exp 1 --model gemini-flash
python benchmark.py run --exp 1 --model qwen-27b
python benchmark.py run --exp 1 --model qwen-35b
```

#### Experiment 2 (7,920 calls/model for full-context models)

```bash
python benchmark.py run --exp 2 --model sonnet-5
python benchmark.py run --exp 2 --model claude-haiku
python benchmark.py run --exp 2 --model gemini-flash
python benchmark.py run --exp 2 --model qwen-27b
python benchmark.py run --exp 2 --model qwen-35b
```

**Resume-safe behavior:** If a run is interrupted (network drop, timeout, rate limit), simply re-run the exact same command. The harness will:
- Skip cases that succeeded (rows with no `error` field)
- Automatically retry cases that failed (`error` field present)
- Never delete or truncate the raw JSONL file (append-only)

Multiple attempts at the same case_id will result in multiple rows in the output file; `score()` correctly handles this by only counting the successful row.

### 3. Partial runs (faster verification)

If you want to verify a subset of rungs or formats without running the full set:

```bash
# Run only the 2k and 16k rungs for gemini-flash (faster, lower cost)
python benchmark.py run --exp 2 --model gemini-flash --rungs 2k,16k

# Run only markdown and plain text for all rungs (4 formats × 2 = skip 2 formats)
python benchmark.py run --exp 2 --model sonnet-5 --formats markdown,plain

# Combine flags for a cheap Exp 2 verification
python benchmark.py run --exp 2 --model sonnet-5 --rungs 2k,16k --formats markdown --limit 10
```

These partial runs are saved to the same `results/raw_exp2_<model>.jsonl` file, not a separate file.

## Scoring and Analysis

Once runs are complete (or sufficiently complete for a preliminary analysis), score and analyze:

```bash
python benchmark.py score
```

This reads all `results/raw_exp{1,2}_*.jsonl` files and writes:
- `results/scored_exp1.csv` — one row per case_id with per-instruction adherence checks
- `results/scored_exp1_by_kind.csv` — per-instruction stratified by rule type (structural vs word-based)
- `results/scored_exp2.csv` — one row per case_id with probe result (correct/incorrect)

Then analyze:

```bash
python benchmark.py analyze
```

This reads the scored CSVs and writes:
- `results/summary_exp1.csv` — mean adherence ± 95% Wilson CI per (model, format, n)
- `results/summary_exp1_by_category.csv` — mean adherence ± CI, stratified by rule category
- `results/summary_exp2_recall.csv` — recall accuracy ± CI per (model, format, rung, depth)
- `results/summary_exp2_false_premise.csv` — sycophancy accuracy ± CI per (model, format, rung, depth)
- `results/summary_exp2_absent.csv` — fabrication rate (inverse accuracy) ± CI per (model, format, rung, depth)
- `results/summary_exp2_anchor_*.csv` — anchor-set results (see "Interpreting Exp 2 Cross-Rung Results Correctly" below)

Also prints summary tables to stdout.

## Interpreting Exp 2 Cross-Rung Results Correctly

**This section is critical. Read it carefully before drawing any conclusions about context-length effects.**

### The Problem: Non-Constant Question Sets Across Rungs

In Experiment 2, each rung (2k, 16k, 64k, 128k, 256k, 512k tokens) has its own slice of the Book of Veyra. The book is sliced to fit each rung's token budget, so:

- **2k rung:** ~34 entities
- **16k rung:** ~274 entities
- **64k rung:** ~1,097 entities
- **128k rung:** ~2,194 entities
- **256k rung:** ~4,388 entities
- **512k rung:** ~8,779 entities (full corpus)

Each rung's **main-set questions** are drawn from entities **only in that rung's slice**. This means:
- 2k rung's 20 recall questions ask about facts from the ~34-entity slice
- 64k rung's 20 recall questions ask about facts from the ~1,097-entity slice
- **These are completely different factual sets.** There is no apples-to-apples comparison.

Additionally, needle depth (10%, 50%, 90%) is computed as a percentage **of that rung's own slice**, so:
- 2k rung's 10%-depth questions ask about entities near position ~3 in a 34-entity sequence
- 64k rung's 10%-depth questions ask about entities near position ~110 in a 1,097-entity sequence

This design is intentional (it tests realistic retrieval scenarios with proportional depth), but it means: **a single hard or easy fact in a rung's main-set question pool can swing that rung's accuracy by 5–10+ percentage points at typical sample sizes (20 questions).**

### The Solution: The Anchor-Set Methodology

To compare across rungs validly, Experiment 2 includes an **anchor set**: a fixed set of ~20 questions from the 2k rung, re-asked *identically* at every other rung (16k, 64k, 128k, 256k, 512k).

**Anchor questions are a true repeated measure.** Same questions, same entities, same facts — only the surrounding context (rung slice size) changes. This gives a paired cross-rung comparison.

### How to Use It

**Rule:** Before citing any main-set cross-rung swing as a finding, check the corresponding anchor-set cells first.

1. **Generate or load summary tables:**

   ```bash
   python benchmark.py analyze
   ```

    This produces:
    - `summary_exp2_recall.csv` (main-set recall)
    - `summary_exp2_anchor.csv` (anchor-set recall probe)
    - `summary_exp2_false_premise.csv` (main-set sycophancy)
    - `summary_exp2_anchor_fp.csv` (anchor-set false-premise probe)
    - `summary_exp2_absent.csv` (main-set fabrication / absent-fact probe)
    - `summary_exp2_anchor_absent.csv` (anchor-set absent-fact probe)
    - `summary_exp2_anchor_disagreements.csv` (automated main-set vs anchor-set disagreement flags)

2. **Compare main-set and anchor-set for the same (model, format, probe_type, depth):**

   Example from a hypothetical run:

   | Model | Format | Probe | Depth | 2k (main) | 16k (main) | 16k (anchor) | 256k (main) | 256k (anchor) |
   |-------|--------|-------|-------|-----------|-----------|-------------|-----------|-------------|
   | gemini-flash | markdown | recall | 50% | 0.95 | 0.70 | 0.95 | 0.85 | 0.90 |

   **Interpretation:**
   - Main-set shows a drop: 2k→16k (0.95→0.70, -25 points)
   - Anchor-set shows no meaningful drop: 2k→16k (0.95→0.95, 0 points)
   - **Conclusion:** The main-set drop is likely a composition artifact (the 16k main-set questions happen to include harder facts), NOT a real context-length effect.

   Another example:

   | Model | Format | Probe | Depth | 2k (main) | 256k (main) | 256k (anchor) | 512k (main) | 512k (anchor) |
   |-------|--------|-------|-------|-----------|-----------|-------------|-----------|-------------|
   | sonnet-5 | plain | false_premise | 90% | 0.80 | 0.75 | 0.70 | 0.60 | 0.55 |

   **Interpretation:**
   - Main-set shows a decline: 256k→512k (0.75→0.60, -15 points)
   - Anchor-set shows a similar decline: 256k→512k (0.70→0.55, -15 points)
   - **Conclusion:** The main-set and anchor-set agree on direction and approximate magnitude — this is a real context-length effect, not an artifact.

3. **Automated disagreement detector:**

   ```bash
   python benchmark.py analyze
   ```

   Also generates `summary_exp2_anchor_disagreements.csv`, which flags any (model, format, probe_type, depth) triplet where the main-set and anchor-set show opposite direction of change (or one shows change while the other is flat). Review these cells manually; they are candidates for composition artifacts.

### Worked Examples

- **Gemini Flash, markdown, recall, 256k to 512k:** Main-set accuracy shows 0.900 to 1.000 (an apparent improvement), but the paired anchor-set accuracy is approximately 1.000 at both rungs (no reversal). **Verdict:** the main-set improvement is a question-composition artifact, not a real effect of context length.
- **Gemini Flash, plain, false_premise, 256k to 512k:** Main-set correction rate shows 0.567 to 0.883 (an apparent improvement), but the paired anchor-set correction rate moves the opposite (expected-decline) direction, 0.917 to 0.850. **Verdict:** the main-set improvement is spurious.

## Cost and Time Expectations

### Experiment 1

- **Calls per model:** 960 (deterministic: 6 N-levels × 4 formats × 2 placements × 20 trials)
- **Time per model:** ~50 minutes – 2.5 hours (estimate, roughly 4.8× the old range; depends on API latency and rate limits)
- **Total for all 5 models:** ~960 calls × 5 models = 4,800 calls
- **Case ID prefixes:** `e1_` = system-prompt placement (original design); `e1u_` = user-turn placement (new). These are new formats, prose, N=120, and user-placement cases — not yet collected in `results/raw_exp1_*.jsonl`. Run `python benchmark.py run --exp 1 --model <name>` per model to collect; resume-safe and will only attempt newly-eligible case_ids.

### Experiment 2

#### Full Run (All 6 rungs, 4 formats, all depths)

- **Calls per model (full-context, e.g., Sonnet 5, Gemini Flash):** 7,920
   - 4,320 main-set calls: 6 rungs × 4 formats × 60 questions × 3 repeats
   - 3,600 anchor-set calls: 1,200 anchor cases × 3 repeats
- **Calls per model (limited context, e.g., Claude Haiku, Qwen):** ~1,500–3,000 (16k/64k/128k rungs only; 256k/512k skipped by automatic context-fit check)
- **Time per model:** 4–24 hours (depending on model, rate limits, and whether prompt caching is enabled)
- **Total for all 5 models:** ~15,000–25,000 calls

#### Cost Estimate (ballpark, assuming typical API pricing)

With prompt caching enabled (input cost ~90% cheaper):
- Sonnet 5: ~$70–$215 per full Exp 2 run (7,920 calls at typical cached rates)
- Gemini Flash: ~$40–$145 per full Exp 2 run (7,920 calls at typical cached rates)
- Claude Haiku: ~$15–$45 per full Exp 2 run (7,920 calls at typical cached rates)
- Qwen (local Ollama): free (no API calls)

**Total for both experiments, all models, with prompt caching:** ~$270–$650 (assuming caching is available and enabled). Note: models with smaller `max_context_tokens` (e.g., Claude Haiku, Qwen) skip 256k/512k rungs via automatic context-fit check, so actual calls may be fewer; the above estimates assume full-context models making the maximum 7,920 calls.

### Cheaper Verification Runs

If you want to verify the harness or test a setup before committing to a full run:

```bash
# Exp 2 with just the two smallest rungs and markdown only
python benchmark.py run --exp 2 --model sonnet-5 --rungs 2k,16k --formats markdown --limit 20

# This runs: 2 rungs × 1 format × 20 questions × 3 repeats = 120 calls
# Time: ~5 minutes
# Cost: ~$1–$3 with prompt caching
```

Then run `score` and `analyze` to verify the pipeline works and spot-check output quality.

## Troubleshooting and FAQ

### Q: I get `APIConnectionError` or `DecodingError` when calling Gemini Flash.

**A:** Gemini Flash requires the `Accept-Encoding: identity` header in the request. Check that your `config.json` includes:

```json
{
  "name": "gemini-flash",
  ...
  "headers": {
    "Accept-Encoding": "identity"
  },
  ...
}
```

If not present, add it to the model's entry. This tells the gateway not to gzip-compress responses, which can arrive corrupted if not properly decoded client-side.

### Q: I get `RateLimitError: 429` or request timeouts.

**A:** This indicates your API provider is rate-limited or overloaded.

1. **Wait and retry:** The harness includes automatic exponential backoff (4 retries with up to 20-second spacing). Wait a few minutes and re-run the same command; it will resume where it left off.
2. **Reduce request rate:** Increase `sleep_between_calls` in `config.json` (default: 5 seconds) to space out requests.
3. **Reduce batch size:** Use `--limit N` or `--rungs`, `--formats` flags to run fewer cases per session.

### Q: I get `RateLimitError` or rejection for an unsupported parameter (e.g., `max_completion_tokens` vs `max_tokens`).

**A:** Different API providers use different parameter names. Check your provider's documentation:

- **OpenAI:** uses `max_tokens`
- **Anthropic:** uses `max_tokens`
- **Some custom gateways:** may map to `max_completion_tokens` or other variants

The harness is hardcoded to use `max_tokens` (via the `openai` SDK). If your provider rejects this, either:
1. File an issue with the repository with your provider name and the actual parameter name required.
2. Temporarily patch the code to use the correct parameter name for your provider (edit the `call_model()` function in `benchmark.py`).

### Q: What are the `*mock*` files in `results/`?

**A:** These are empty test leftovers from development. Ignore them; they do not contribute to results.

### Q: My run was interrupted. Do I need to manually edit the JSONL file?

**A:** No. The harness is resume-safe. Simply re-run the exact same command:

```bash
python benchmark.py run --exp 2 --model sonnet-5
```

It will:
- Skip cases that already have a successful row (no `error` field)
- Automatically retry cases that failed (rows with `error` field)
- Append new results to the existing file

### Q: How do I retry cases that were flagged for poor quality output (duplicates, incoherent responses)?

**A:** Use the `--retry-flagged` flag (Experiment 1 only):

```bash
python benchmark.py run --exp 1 --model qwen-27b --retry-flagged
```

This appends exactly one fresh API call per case_id that `score()` previously flagged as containing duplicate content or other degenerate output. Original rows remain untouched. This is useful for models that intermittently produce garbage output that still reports success to the API (e.g., Gemini Flash's known content-leak issue).

### Q: I want to run a partial subset and merge results later. Can I run models in parallel?

**A:** Yes, the JSONL output files are per-model, so you can run multiple models concurrently in separate shell sessions or batch jobs:

```bash
# Terminal 1
python benchmark.py run --exp 2 --model sonnet-5

# Terminal 2 (in parallel)
python benchmark.py run --exp 2 --model claude-haiku

# Terminal 3 (in parallel)
python benchmark.py run --exp 2 --model gemini-flash
```

Once all runs complete, run `score` and `analyze` once to merge all results.

### Q: Can I use a different model or provider?

**A:** Yes. Add a new entry to the `models` array in `config.json` with the correct `api`, `base_url`, `model` ID, `max_context_tokens`, and `token_multiplier` fields. The `token_multiplier` is critical for Exp 2 context-fit checks; if unmeasured for your model, use 1.6 as a conservative default (see `METHODOLOGY.md` for details).

Then run:

```bash
python benchmark.py run --exp 1 --model your-model-name
python benchmark.py run --exp 2 --model your-model-name
```

### Q: How do I verify that `gen` is deterministic?

**A:** See the "Determinism Verification" section above. Regenerate the corpus twice and compare with `diff` or `md5sum`. Byte-for-byte identity proves determinism.

### Q: Can I modify the corpus or cases?

**A:** No. For reproducibility and to maintain content-identity across the four formats, never hand-edit `cases/` or `book/`. If you need to regenerate due to a code change, run `python benchmark.py gen` — this will deterministically recreate the corpus from seed 42, overwriting the old version.

### Q: What does `diagcache --model <name>` do?

**A:** It is a read-only diagnostic command that tests API connectivity and checks whether prompt caching is enabled for a given model, without generating any results or billing charges. Useful for a quick sanity check before a full run.

```bash
python benchmark.py diagcache --model sonnet-5
```

If it succeeds, your API key and endpoint are valid. If it fails, the error message will indicate why (e.g., invalid key, endpoint unreachable, model not found).
