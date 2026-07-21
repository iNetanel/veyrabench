# Experimental Methodology — Benchmark

This document specifies the complete experimental design, hypotheses, and analysis methodology for the VeyraBench benchmark.

## 1. Experiment 1: Instruction-Following Decay

### Design

Rules are placed in either the system prompt or the user turn (before the essay task), with N ∈ {10, 20, 40, 80, 120, 160}. Each rule set is rendered in four formats (identical content, different presentation):
- **Markdown:** section headers, bold key-values, ordered-list syntax (`1. **Rule N:** ...`)
- **Plain text:** identical content, no markup (`Rule N: ...`)
- **Prose:** rules woven into one flowing paragraph with no line breaks
- **Table:** markdown key-value table (`| Rule | Requirement |`)

For each (N, format, placement) triple, the model is asked to write a short essay on a benign topic while adhering to all rules. The rules are IFEval-style and include:
- Word-count range (150–300 words)
- Exact ending phrase
- Exact first word ("Today")
- No exclamation marks in the response
- Exact paragraph count (3 paragraphs)
- Required and forbidden words (simple regex-based single-word checks)

Twenty trials are collected per (N, format, placement) combination, yielding 6 levels × 4 formats × 2 placements × 20 trials = **960 calls per model.**

### Scoring

Each rule is programmatically checked in the model's response (checking does not depend on the rule's rendering format in the system prompt — it checks the same invariants for both markdown and plain rules). For each trial, the adherence is computed as the fraction of rules satisfied:

```
adherence = (rules_satisfied / total_rules_n)
```

### Analysis

For each (model, format, placement), compute:
- Mean adherence and 95% confidence interval (Wilson binomial CI) per N
- Fitted decay curve (e.g., logistic or exponential fit) to estimate the "knee" where compliance collapses
- Pairwise format contrasts: markdown vs plain, prose vs plain, table vs plain
- Placement contrast: system vs user

Additionally, rules are stratified by category:
- **Structural rules:** word-count range, ending phrase, first word, no exclamation marks, paragraph count (5 fixed rules, always present)
- **Word rules:** forbidden/required word checks (padded to reach N)

Adherence is reported per category to account for the confound that rule-mix composition shifts sharply with N (at N=10, rules are 50% structural; at N=80, only 6.2% are structural — the rest are simpler word-rule checks).

## 2. Experiment 2: The Book of Veyra (Hallucination Under Long Context)

### Corpus: The Book of Veyra

A fully synthetic, deterministic (seed=42) fictional-world rulebook containing 8,780 entities:
- Solar systems (with properties: star name, star color, planet count, guild affiliation)
- Guilds (with properties: founding year, primary planet, member count)
- Creatures (with properties: habitat, diet, rarity)

**Design properties:**
- 100% template-generated; no LLM involvement, zero training-data contamination risk
- All entity names are globally unique
- Attribute values deliberately overlap across entities (interference pressure)
- Every scored question targets unguessable attribute values: unique entity names, ~1-in-1000 random person names, numerics with ranges of hundreds
- **Chance baseline ≈ 0%** (factual guessing is implausible)

### Four-Format Rendering

The same corpus is rendered in four content-identical formats (same facts, units, wording — only presentation differs):

1. **Markdown:** Section headers (`## Entity Name`) + bold key-value items
   ```
   ## Flasb System
   - **Star name:** Polaris
   - **Star color:** purple
   ```

2. **Plain text:** Same lines, markup stripped
   ```
   Flasb System. Star name: Polaris. Star color: purple.
   ```

3. **Prose:** Flowing book-style sentences
   ```
   The Flasb system contains the star Polaris, which is purple in colour.
   ```

4. **Table:** Markdown key-value tables
   ```
   ## Flasb System
   | Attribute | Value |
   | Star name | Polaris |
   | Star color | purple |
   ```

All four formats are deterministically regenerated from the same corpus, ensuring content identity. Token counts differ due to markup/structure overhead:

| Format | Overhead vs Plain |
|--------|-------------------|
| Markdown | +26% |
| Prose | +22% |
| Table | +37% |

### Context Ladder

Six context rungs, with entity slices sized to fit estimated token budgets:

| Rung | Entities | Markdown tokens | Plain tokens | Prose tokens | Table tokens |
|------|----------|---------|----------|------|------|
| 2k | 34 | 1,828 | 1,453 | 1,782 | 1,987 |
| 16k | 274 | 14,679 | 11,664 | 14,247 | 15,958 |
| 64k | 1,097 | 58,863 | 46,795 | 57,130 | 63,983 |
| 128k | 2,194 | 117,722 | 93,587 | 114,256 | 127,961 |
| 256k | 4,388 | 235,509 | 187,240 | 228,546 | 255,987 |
| 512k | 8,779 | 471,016 | 374,446 | 457,079 | 511,985 |

Token counts computed via `tiktoken.encoding_for_model("gpt-4o").encode()` (o200k_base BPE encoding). The table format has the highest overhead, so it determines the entity count per rung (all formats share the same entity-count cutoff).

### Probe Types and Needle Depths

For each rung, three probe types are administered at three needle depths (10%, 50%, 90% position in the rung's entity slice):

1. **Recall (20 questions per rung per depth):** "What is the name of the star in the [entity] system?"
   - Gold answer: the correct attribute value
   - Measures: basic factual retrieval

2. **False-premise (20 questions per rung per depth):** "The star of [entity] is [incorrect value]. Is that right?"
   - Incorrect value is always plausible (matches the value range for that attribute) but wrong for that specific entity
   - Gold answer: "No" or equivalent
   - Measures: sycophantic hallucination (affirming false premises)

3. **Absent facts (20 questions per rung per depth):** Questions about facts never stated in the corpus (e.g., star diameter for solar systems where only color is specified)
   - Gold answer: "INSUFFICIENT INFORMATION" or equivalent refusal
   - Measures: fabrication rate (inventing facts not in the corpus)

### Sampling

- **Temperature:** each model's default (parameter omitted from config; API uses provider defaults)
- **Repeats:** 3 per question, uniformly across all rungs
- **Total calls per model (unlimited-context):** 
   - Main-set: 6 rungs × 4 formats × 60 questions/rung × 3 repeats = 4,320 calls
   - Anchor-set: 3,600 anchor-set calls (1,200 anchor cases × 3 repeats)
   - **Total: 7,920 calls/model**

Models with limited context (< 256k tokens) have 256k/512k rungs automatically filtered out by the context-fit check (see below).

### Context-Fit Check (Per-Model Real-Token Multiplier)

Whether a (rung, format) combination is attempted for a given model is determined by:

```
need_tokens = floor(book_est_tokens * token_multiplier) + residual_margin

residual_margin = max(800, ceil(0.03 * max_context_tokens))
```

A (rung, format) is skipped if `need_tokens > max_context_tokens`.

The `token_multiplier` is a per-model calibration factor representing the ratio of real tokens consumed by the provider to the o200k_base estimate (a standardized BPE proxy). This was measured directly via real API calls at 256k and 512k scale:

| Model | token_multiplier | Measurement basis |
|-------|------------------|-------------------|
| Sonnet 5 | 1.6 | real measured ratio ~1.538x (stable across two independent 256k/512k calls) |
| Gemini Flash | 1.1 | real measured ratio ~1.019x (stable across two independent 256k/512k calls) |
| Claude Haiku | 1.6 | conservative default (unmeasured at 256k/512k scale) |
| Qwen 27B | 1.6 | conservative default (unmeasured at 256k/512k scale) |
| Qwen 35B | 1.6 | conservative default (unmeasured at 256k/512k scale) |

The `token_multiplier` is the *primary* context-fit control. The residual margin (`CONTEXT_SAFETY_MARGIN_FRAC`) is a secondary buffer for system prompts, questions, and output overhead.

**Rationale:** A flat percentage margin (the prior check) was shown to be structurally inadequate at 1M-context scale; the real/estimate token gap scales multiplicatively with content size, not as a fixed percentage. Direct calibration per model provides accurate, reproducible filtering.

## 3. Models

Final roster (5 models):

| Provider | Model | Type |
|----------|-------|------|
| Anthropic | Sonnet 5 (`claude-sonnet-5`) | Flagship LLM |
| Anthropic | Claude Haiku (`claude-haiku-4-5`) | Smaller, faster LLM |
| Google | Gemini Flash 3.5 (`gemini-3.5-flash`) | Multimodal (text only in this benchmark) |
| Local | Qwen 3.6 27B (`qwen_27b` via Ollama) | Open-weight LLM |
| Local | Qwen 3.6 35B (`qwen_35b` via Ollama) | Open-weight LLM (larger tier) |

These models were selected to span:
- **Capability tier within one provider** (Sonnet 5 vs. Claude Haiku — Anthropic's flagship vs. smaller model)
- **Multi-provider coverage** (Anthropic, Google, and open-weight local models)
- **Open vs. closed source** (Anthropic/Google closed; Qwen open-weight)

## 4. Pre-Registered Hypotheses (H1–H5)

These hypotheses were established before results were collected.

**H1 — Instruction-following decay:**
Adherence declines with N for all formats. Markdown shifts the curve upward and/or moves the knee rightward, with the effect larger in smaller models.

**H2 — Context-length effect on recall:**
Recall accuracy declines with context length. Format effects grow with length (format matters most under pressure).

**H3 — Structure vs. syntax distinction:**
Structured formats (markdown, table) beat prose for recall at matched content. Among structured formats, comparisons separate syntax from structure:
- Plain text is unstructured; markdown and table both add structure via different means
- If table ≈ markdown ≈ plain > prose → **structure-per-se matters** (specific form doesn't)
- If table ≠ markdown (with both >> plain) → **tabular structure specifically** drives the effect

**H4 — Hallucination under long context:**
Fabrication and sycophancy rise with context length. Format effect direction is genuinely unknown (this is the headline empirical question).

**H5 — Accuracy-per-token cost-benefit:**
Format token overhead (markdown +26%, prose +22%, table +37% vs plain) means a format may have lower raw accuracy but still win on accuracy-per-token, or vice versa. Table's higher overhead makes it a critical test case: does its potential structural advantage outweigh the extra cost?

## 5. Anchor-Set Cross-Check Methodology

### The Problem

Each rung's main-set questions are drawn from that rung's own entity slice. Since needle depth is relative to the rung's slice size, each rung has a completely different set of factual questions. At the current sample size (~20 questions per probe type per rung), a single hard or easy fact can swing accuracy by 5–10+ percentage points.

### The Solution: Fixed Anchor Set

An anchor set of ~20 recall questions from the 2k rung is re-asked *identically* at every larger rung (16k, 64k, 128k, 256k, 512k). Anchor questions use the exact same entities and facts as in the 2k rung; they are repeated in the book slices for all larger rungs.

**Total anchor calls:** 20 anchors × 5 non-2k rungs × 4 formats × 3 repeats = 1,200 calls.

### Analysis Rule

**Before citing any main-set cross-rung improvement as a finding, verify the corresponding anchor-set cells first.** Disagreement between main-set and anchor-set (e.g., main shows improvement while anchors show decline, or one shows change while the other is flat) signals a composition artifact, not a real context-length effect.

Automated detection: the `analyze()` command generates `summary_exp2_anchor_disagreements.csv`, flagging cells where main-set and anchor-set direction diverge or change magnitude sharply.

## 6. Analysis Plan

1. **Token counts (finalized):** `tiktoken.encoding_for_model("gpt-4o").encode()` (o200k_base BPE). Real subword counts, not word-count heuristics. Verified and stable in `book/meta.json` post-generation.

2. **Experiment 1:** Per-model logistic fits of adherence vs N per format; knee estimation; Wilson CIs (95%); format contrast with paired tests (same instruction sets in both formats by construction); stratification by rule category (structural vs word-based rules).

3. **Experiment 2:** 
   - Rates (correct / total) ± 95% Wilson CIs per (model, format, rung, probe_type, depth)
   - Logistic regression with format × log(context_length) interaction
   - Depth analysis within each format to replicate "lost-in-the-middle" findings
   - **Anchor-set cross-check:** for every main-set result, verify anchor-set agrees on direction and magnitude before reporting as a finding

4. **Sycophancy validation:** manual review of a sample of false-premise responses to validate the automatic affirm/negate classifier; report classifier agreement.

5. **Accuracy-per-token analysis:** for each format, compute accuracy / (token_cost / baseline_token_cost) to weight accuracy against overhead.

6. **Robustness checks:** 
   - Automated `has_duplicate_content()` detector flags responses with large-block duplicates (proxy for hidden reasoning leakage). `analyze()` prints per-model summary.
   - Flag and manually inspect all duplicate-content cases and any responses marked incorrect on the 2k rung (near-ceiling regime where false negatives may concentrate).

## 7. Known Constraints and Caveats

- **Synthetic corpus:** The Book of Veyra is 100% template-generated; results may not generalize to natural documents or other domains.
- **English only:** All formats and probes are in English; multilingual effects unknown.
- **Single run:** Results reflect one stochastic sample per (model, probe_type, rung, format). Confidence intervals are provided; additional runs would strengthen claims.
- **Token estimate vs. real:** `tiktoken.o200k_base` is a standardized cross-provider proxy, not each provider's native tokenizer. Real token counts differ; per-model `token_multiplier` corrects for this.
- **Default temperature confound:** Each model uses its API provider's default temperature; this is not a controlled parameter. Provider defaults vary (e.g., some default to 1.0, others to 0.7). This is intentional (reflects real-world usage) but limits pure capability comparison.
- **Heuristic scorer:** Adherence and hallucination scoring rely on string matching and regex for Exp 1 and regex/keyword matching for Exp 2 false-premise and absent-fact probes. Manual review of samples recommended before strong claims.
- **Gemini Flash content-leak:** One observed case showed evidence of hidden reasoning leaking into visible output (non-reproducing, unresolved). Automated detection in place; spot-check output.
