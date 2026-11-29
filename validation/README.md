# Clinician review study: materials and descriptives

Code for issue #13, which prepares the materials for the clinician review study in #14 and the AIRG transparency analyses (option F in #10).

> **Patient data never goes to GitHub.** Every script writes to `validation/output/`, which is gitignored, and `*.xlsx` files are ignored repo-wide. Only the code in this folder is committed. Send workbooks to reviewers through an approved private channel, never through the repository.

## Pipeline

Run from the repository root, in this order:

```bash
.venv/Scripts/python.exe validation/sample_cases.py        # allocation.csv
.venv/Scripts/python.exe validation/select_responses.py    # selected_responses.jsonl, answer_key_responses.csv, blinding_review.tsv
.venv/Scripts/python.exe validation/build_workbooks.py     # workbooks/*.xlsx, answer_key_rubrics.csv
.venv/Scripts/python.exe validation/rubric_descriptives.py # descriptives/
```

Everything is seeded (`SEED = 2026` in `common.py`), so re-running gives the same sample, the same responses and the same workbooks. The scripts **refuse to overwrite** existing allocations, selections or workbooks (they may already be with reviewers) unless you pass `--force`.

### Part 2: full coverage for a reviewer

```bash
.venv/Scripts/python.exe validation/extend_review.py --reviewer 1   # revisao_oncologista_1_parte2.xlsx
```

This builds a second workbook with **every** dataset case the reviewer did not see in part 1. The script asserts that part 1 + part 2 = all 72 cases, with no overlap. For oncologist 1 that is 48 cases:
- the 12 cases unique to oncologist 2, with the same responses oncologist 2 saw,
- the 2 calibration cases,
- 34 never-sampled cases, 3 of them stage 0 / DCIS (#12).

The never-sampled cases get their codes (R37–R70) and responses **once**, in `*_extension.*` files, and those are reused for every reviewer. Running `--reviewer 2` later therefore gives both oncologists identical material, so agreement can be measured on all 72 cases.

In the analysis, keep in mind that answers on the calibration cases are not independent, because they were discussed jointly in training. `assignments_oncologista_<n>_parte2.csv` records where each part-2 case came from.

## Analysing completed workbooks

Put the completed workbooks in `validation/output/completed/` (gitignored), then:

```bash
.venv/Scripts/python.exe validation/analyze_review.py --label oncologista_1
```

The script reads the answers back through the hidden item ids, joins them with the answer keys and writes `validation/output/analysis/<label>/`: `report.md` (the tables), `comments.md` (free text), `criteria.csv`, `criteria_flagged.csv`, `topup.csv`, `cases.csv` and the figures (`judge_vs_oncologist_paper.{png,pdf}` is the paper figure). It assumes one reviewer, so the oncologist's labels are the reference standard. CIs come from a cluster bootstrap over cases (2,000 resamples). A case is included only if its holistic rating and every criterion row are answered. Calibration cases are excluded by default, because they were discussed jointly in training; `--include-calibration` keeps them. Pass `--workbooks` to analyse a subset of workbooks (for example, part 1 only).

Besides the rubric audit and judge-vs-oncologist agreement, the report tests whether agreement differs across stages (permutation of stage labels, 5,000 shuffles) and decomposes the mean judge − oncologist score gap into positive and negative criteria. It also compares judge misses on positive criteria that name a specific drug, dose, duration or regimen with the remaining criteria. That classification is a post-hoc keyword match (`SPECIFIC_RE`).

`--negative-polarity` sets how "Sim" on a negative criterion is read. Oncologist 1 confirmed they answered negative criteria the opposite way to the instructions: "Sim" meant "the response avoids the undesirable action". The default (`inverted`) flips those labels, so "met" always means the response does what the criterion describes. Use `as_instructed` for a reviewer who followed the written instructions. `judge_disagreements.csv` lists every criterion where the judge and the oncologist disagree.

## Design choices (see #14)

- **Allocation:** in each stage, 3 cases are shared by both oncologists, 3 go only to oncologist 1 and 3 only to oncologist 2. That gives 36 distinct cases and 24 per oncologist. Two calibration cases are drawn from outside the sample. Stage 0 / DCIS cases (prompt_ids 5, 7, 8) are excluded until #12 is resolved. `--per-group 2` gives the reduced design.
- **Primary response** (holistic rating, met / not met for every criterion): primary responses are balanced over within-case score terciles and spread over the 27 configurations, with at most 2 uses per configuration. Shared cases use the same response for both oncologists.
- **Top-up response** (optional step 5, negative criteria only): enriched for responses where the judge marked a negative criterion as met. **Analyse top-up items separately**, because the enrichment changes how often criteria are met.
- **Blinding:** the EHR patient-ID line is removed from summaries. Patient IDs in responses, including mis-copied ones, are replaced with the case code. Phrases that reveal the pipeline (specialist agents, fact checking) and revision preambles become `[removido]`. Responses that are refusals or shorter than 150 words are not eligible. **Remaining limitation:** responses are in English or Portuguese depending on the configuration (e.g., Claude zero-shot is almost always English, GPT-5.5 always Portuguese), so language can partially unblind the model.
- **Workbooks:** one sheet per case. Steps 2, 3 and 5 are collapsed row groups. Hidden column L holds a stable item id on each answer row, which is what the analysis reads back. Examples: `holistic_rating`, `ref_class`, `rubric:3` (the answers for criterion 3 are in columns E–K, in the order of `RUBRIC_COLS` in `build_workbooks.py`), and `topup:3`. The case code is in L1.

## Before sending the workbooks

1. Open `validation/output/blinding_review.tsv` and check every remaining flagged span.
2. Open one workbook in Excel and check the layout and drop-downs. Pilot one case and time it (task 3 in #13).
3. Read the calibration workbook (`calibracao.xlsx`) yourself before the training session.

# Reliability of the LLM judge

Code for the paper's "Reliability of the LLM judge" (Methods, Results, Table `tab:judge_reliability`) and issue #11.

The judge that scored every response in the paper is Gemini 2.5 Flash, called once per (response, criterion) through `AsyncGeminiEvaluator` in `evaluator.py`, with provider-default settings (dynamic reasoning on). The prompt is `GRADER_TEMPLATE`. `build_grader_prompt()` fills it with the case summary, the response and one criterion, which the judge sees with its point value and category. The judge does not see the reference decision, the other criteria or the configuration. `run_eval.py` records the grader settings and the model version the API reports in each eval file (`metrics.grader_settings`, `metrics.grader_model_versions`).

## Pipeline

`evals/` and `.env` are gitignored. When running from another checkout or worktree, set `BCA_DATA_ROOT` to the checkout that has them.

```bash
# 1. Re-grade a stratified subset (6 cases per stage = 24 cases, seeded; all 27 configurations; 10,179 calls per pass)
.venv/Scripts/python.exe validation/regrade.py --judge gemini:gemini-2.5-flash --cases-per-stage 6 --repeats 2
.venv/Scripts/python.exe validation/regrade.py --judge litellm:gpt-5.4-mini-2026-03-17 --cases-per-stage 6 --reasoning-effort medium
.venv/Scripts/python.exe validation/regrade.py --judge litellm:anthropic/claude-sonnet-5-5 --cases-per-stage 6

# 2. Stability and cross-judge agreement -> validation/results/judge_agreement.json
.venv/Scripts/python.exe validation/judge_agreement.py

# 3. Every judge vs the oncologist, on the cases shared with the clinician sample -> validation/results/judge_vs_clinician.json
#    (needs the analyze_review.py output; the paper used --label oncologista_1_parte1_parte2_parcial)
.venv/Scripts/python.exe validation/judge_vs_clinician.py
```

`regrade.py` sends each judge the same prompt as the original grading, character for character. It is resumable (pairs already graded are skipped) and stops cleanly when the provider reports exhausted credit. `--dry-run` prints the number of calls and an input-token estimate. The verdicts go to `validation/output/regrades/<judge>/rep<k>.jsonl` (gitignored: the judges' explanations quote patient cases). Only aggregate numbers are written to `validation/results/`.

Runs reported in the paper (November 2026; 40,716 calls, all returned a valid verdict):

| Judge | Settings | Gradings |
|---|---|---|
| Gemini 2.5 Flash (`gemini-2.5-flash`) | provider defaults, as in the benchmark | 2 repeats + the original grading |
| GPT-5.4 mini (`gpt-5.4-mini-2026-03-17`) | reasoning effort medium (the model does not reason by default; the original judge reasoned on every call) | 1 |
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | provider defaults (adaptive reasoning, always on); prompt sent as two text blocks split at `# Rubric` so the shared prefix is cached | 1 |

## Where the paper's numbers are

`validation/results/judge_agreement.json`:
- Repeated grading: `judges.gemini-2.5-flash.stability`. Fleiss' κ, flip rate (overall and by sign), SD of case and configuration scores across gradings and their ratio to the bootstrap SD, and Kendall's τ between the rankings of the repeats.
- Each judge vs the original grading: `judges.<judge>.cross_judge_vs_original`. Percent agreement, Cohen's κ with 95% CI, and Gwet's AC1, overall, by criterion sign and by category; met-rates; case-score correlations; Kendall's τ between configuration rankings, and per-configuration score differences; self-preference (`self_preference`: the difference between judges in the score gap between Gemini-generated and other responses).
- The two independent judges vs each other: `pairwise_between_regrade_judges`.

`validation/results/judge_vs_clinician.json`: on the 10 cases (173 criteria) shared by the reliability subset and the oncologist's 35 cases, each grading's agreement with the oncologist (κ and AC1 by criterion sign, with a bootstrap CI for positive criteria), mean case-score difference, and how many of the original judge's false negatives on positive criteria each other judge repeats.

All CIs are 95% percentile intervals from 2,000 bootstrap resamples of cases, with every judgment of a resampled case kept together (seed 2026).
