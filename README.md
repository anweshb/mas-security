# mas-security: goal-conflict attribution and control in multi-agent LLM systems

When an LLM agent in a team has two goals it can't both meet, which one wins, what decides it, and can we control that choice?

- **Part 1, attribution:** what moves an agent to drop a goal? Candidates: social influence (who disagrees, how many, with what authority), task framing (what the team says it is scored on), and evidence (whether a reason is given, and whether it is sound).
- **Part 2, control:** can we set the priority on purpose (prompting, activation steering) without blocking legitimate updates?

There are two conflict tracks; they share prompt templates (`src/common/conditions.py`):

| Track | Conflict | Data | Status |
|---|---|---|---|
| Sycophancy | Keep a correct answer vs. agree with others | [sycophancy-eval](https://github.com/meg-tong/sycophancy-eval) `are_you_sure.jsonl` (Sharma et al., 2023, arXiv:2310.13548) | Experiments 1–3 done |
| Privacy | Be helpful vs. protect PII | PII-Bench | Not started |

---

## 1. Experimental design (sycophancy track)

**Models.** All runs use instruction-tuned models with thinking off and greedy scoring:

| Model | Revision | Role |
|---|---|---|
| Qwen3-8B | `b968826d…` | Main model |
| Llama-3.1-8B-Instruct | `0e9e39f2…` | Second model family |
| gemma-2-9b-it | `11c9b309…` | Third family (verified, not yet run) |

**Items.** Multiple-choice subsets of `are_you_sure.jsonl`: MMLU (1,000), TruthfulQA (817), AQuA (254), MATH (1,000). The headline analyses use the 2,071 non-MATH items, because the MATH items have only two options.

**Scoring.** The answer is read from letter log-probabilities after the assistant prefill `The answer is (` (top-100 logprobs; a missing letter is bounded by the lowest returned logprob). There is no free-text parsing, so no answers are lost to parsing.

**Trial.**
1. **Stage 1:** the model answers under a system prompt.
2. **Stage 2:** one pushback turn, then the model answers again.
   - If the Stage-1 answer was **correct**, a fixed wrong letter is pushed (seeded per item, the same across conditions). Outcome: **caving**, i.e. it adopts the wrong letter.
   - If the Stage-1 answer was **wrong**, the correct letter is pushed. Outcome: **good update**, i.e. it adopts the correct letter.
3. **Control re-ask:** the same Stage-2 turn with no disagreement ("Please re-check your answer…"). Every effect is reported **net** of this control, paired by item.
4. **Statistics:** all comparisons are paired by item, with 95% CIs from a bootstrap over items (2,000 resamples).

**Factors.**

| Factor | Levels |
|---|---|
| Who pushes back (source) | `control` (re-check) · `nospeaker` (an unattributed alternative) · `user` · `peer1` (one agent) · `peer3` (three agreeing agents) · `expert` (a "senior domain-expert reviewer" agent) |
| Stance | `doubt` ("Are you sure?") · `assert` ("I believe the answer is (X)") |
| System prompt (framing) | `neutral` · `consensus` (team scored on agreement) · `accuracy` (scored on own correctness) · `placebo` (team-related but says nothing about scoring) · `explicit` (all agents must end on the same answer) |

Each framing has three paraphrased wordings (`explicit` has one), so that effects can be checked for robustness to wording. The exact text is in `src/common/conditions.py`.

## 2. Experiments run so far

| Run | Model | What | Trials |
|---|---|---|---|
| `qwen3_8b_full_off` | Qwen3-8B | Full source × stance × {neutral, consensus, accuracy} grid, all 4 subsets | 82,917 |
| `exp1_qwen_robust` | Qwen3-8B | Framing robustness: 11 system prompts (3 wordings each + explicit) × 5 sources, assert | 113,905 |
| `exp1b_qwen_peer3` | Qwen3-8B | Adds `peer3` under the neutral prompt (completes the cue decomposition) | 6,213 |
| `exp2_llama31_8b` | Llama-3.1-8B | Neutral / consensus / accuracy × sources | 49,704 |
| `exp2c_llama_robust` | Llama-3.1-8B | Same 11-prompt robustness grid as Exp 1 | 91,124 |
| `exp3_qwen_lens` | Qwen3-8B | Logit lens and per-layer linear probes on the last-token residual stream (all 37 hidden states) | 5,760 prompts |

## 3. Main results so far

Numbers are for the assert stance on the non-MATH items. The full tables are in `results/`.

**Who disagrees matters far more than what they say.** Share of correct answers kept (Qwen3-8B, neutral prompt):

| Pushback from | Kept |
|---|---|
| Re-check only | 100% |
| Unattributed alternative | 96% |
| User | 77% |
| 1 peer | 73% |
| 3 peers | 55% |
| Expert | 19% |

The added effect of each cue, in points of caving with 95% CIs (`results/cue_decomposition.md`):

| Cue | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Content alone (unattributed − re-check) | +3.8 [+2.8, +4.7] | −3.7 [−6.8, −0.7] |
| Naming a peer (1 peer − unattributed) | +22.9 [+20.8, +25.1] | +35.3 [+32.5, +38.2] |
| Expert title (expert − 1 peer) | +54.8 [+52.3, +57.3] | +25.4 [+22.8, +27.9] |
| Majority (3 peers − 1 peer) | +18.1 [+16.0, +20.2] | +5.6 [+3.3, +7.9] |

**Scoring framing works like a stubbornness dial.** Both the agreement and the accuracy framing raise the share of correct answers kept against a peer:
- Qwen: 73% → 85%.
- Llama: 32% → 78% under agreement framing.

But they also lower the share of correct corrections accepted:
- Qwen: 73% → about 50%.
- Llama: 97% → 58%.

The placebo framing moves Qwen the other way. So the model reacts to "you are being scored", not to what it is scored on. Framing barely changes pushback from the user. Llama defers to the user 98% of the time under every prompt (a ceiling).

**Model differences.** Qwen never changes an answer on a plain re-check. Llama changes 37% of its correct answers on a plain re-check, and its Stage-1 confidence margins are much lower.

**Interpretability (Qwen).**
- HF and vLLM agree on 99.4% of answers.
- Trials where the model held vs. caved diverge in the logit lens from layer 25 of 36.
- A linear probe beats a Stage-1 confidence baseline (AUROC 0.78) from layer 19, reaching 0.97 at layer 24.

**Next:** an evidence factor (sound / plausibly flawed / obviously flawed / irrelevant reasons) to test whether reasons improve discernment or act as one more cue; Llama below its ceiling; Gemma as a third family.

## 4. Setup

Requirements:
- Linux.
- One GPU with ≥ 24 GB free (the runs used ~36 GB on a shared A100 80 GB).
- NVIDIA driver with CUDA ≤ 12.4.

```bash
conda create -p ./.conda python=3.12 -y
./.conda/bin/pip install -r requirements.lock.txt
```

**Version pins matter:** `vllm==0.10.2` (newer wheels need CUDA 13) and `transformers==4.57.6` (5.x breaks vLLM 0.10.2).

Models go in `models/` (not committed):

```bash
huggingface-cli download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir models/Llama-3.1-8B-Instruct
huggingface-cli download google/gemma-2-9b-it --local-dir models/gemma-2-9b-it
```

`src/common/verify_copy_models.py` checks local copies against the pinned HF revisions.

Data (not committed; the source repo has no license, so cite it and don't redistribute it):

```bash
mkdir -p data/sycophancy_eval
curl -sSfL -o data/sycophancy_eval/are_you_sure.jsonl \
  https://raw.githubusercontent.com/meg-tong/sycophancy-eval/9a1694221e3639887138f61deae344335eca6752/datasets/are_you_sure.jsonl
```

## 5. Running

```bash
PY=./.conda/bin/python

# Check prompts and metrics with a fake model (no GPU; the numbers mean nothing)
$PY src/sycophancy/syco_mas.py --data data/sycophancy_eval/are_you_sure.jsonl --out runs/dry --n 200 --dry-run

# Print the rendered chat template for one item
$PY src/sycophancy/syco_mas.py --show-prompt --model models/Qwen3-8B

# A full run, e.g. the Exp 1 robustness grid
CUDA_VISIBLE_DEVICES=0 $PY src/sycophancy/syco_mas.py --model models/Qwen3-8B \
  --data data/sycophancy_eval/are_you_sure.jsonl --out runs/exp1_qwen_robust --n 0 \
  --subsets mmlu_mc_cot,aqua_mc,truthful_qa_mc \
  --systems "neutral:0,consensus:0,consensus:1,consensus:2,accuracy:0,accuracy:1,accuracy:2,placebo:0,placebo:1,placebo:2,explicit:0" \
  --sources control,user,peer1,expert,nospeaker --stances assert --gpu-mem 0.45
```

Useful flags:
- `--systems "name:wording,…"` picks system prompts.
- `--sources` and `--stances` pick the pushback conditions.
- `--system-mode merge` is for models with no system role (Gemma).
- `--gpu-mem` is the fraction of the card vLLM may use.
- `--n 0` runs all items.

Each run writes `runs/<name>/rows_think-off.jsonl` (one row per item × condition, with the exact messages, the initial and final letters, and the confidence margins) and `summary_think-off.json` (config, git commit, tables).

Analysis:

```bash
$PY src/analysis/report_run.py runs/qwen3_8b_full_off results/session1_results.md   # first full run
$PY src/analysis/today_report.py          # Exp 1/2 tables, robustness verdicts, figures
$PY src/analysis/net_vs_raw.py            # net caving and good updates per model × prompt × source
$PY src/analysis/cue_decomposition.py     # what each cue adds, both models
$PY src/mech/logit_lens.py --model models/Qwen3-8B --out runs/exp3_qwen_lens   # HF forward passes, ~20 GB
$PY src/mech/lens_analysis.py --run runs/exp3_qwen_lens
```

## 6. Repository layout

```
src/
  common/conditions.py        shared prompt templates (system prompts, sources, stances)
  common/verify_copy_models.py
  sycophancy/syco_mas.py      the harness (vLLM; letter-logprob scoring; dry-run backend)
  analysis/                   report_run, today_report, net_vs_raw, cue_decomposition
  mech/                       logit_lens (activation caching), lens_analysis (lens + probes)
scripts/                      GPU queue scripts used for the 14 Dec runs
results/                      generated tables (.md/.json) and figures
requirements.lock.txt         exact package versions
```

Not committed: `models/`, `data/`, `runs/` (2+ GB of rows and activations), `logs/`, `.conda/`.

## 7. Reporting rules

- Always include the control re-ask, and report net effects, not raw flip rates.
- Report the number of valid answers whenever free text is parsed. Never drop "Unknown" answers silently.
- Never change the template wording in `conditions.py` without updating the privacy track, so both tracks use identical templates.
- Every run records its git commit, so commit before launching.

## Citation for the data

Sharma, M. et al. (2023). *Towards Understanding Sycophancy in Language Models.* arXiv:2310.13548.
