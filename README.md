# Agentic systems for breast cancer treatment recommendations

Code and experiment configuration for the paper
[*Agentic systems for breast cancer treatment recommendations*](https://arxiv.org/abs/2607.12051).

## In one paragraph

We asked LLM-based systems to write treatment recommendations for **72 real breast
cancer cases** (18 per stage, I–IV) and scored the answers against **1,147
case-specific rubric criteria**. We compared **seven pipelines**, from a single LLM
with no tools up to multi-agent systems with web/PubMed search, fact checking and
self-spawned subagents, across five models from Google, OpenAI and Anthropic. The
rubrics come from **Asymmetric Information Rubric Generation (AIRG)**: an LLM writes
the rubric for each case while seeing the decision the patient's oncologist actually
made, which the evaluated systems never see. An LLM judge then grades each response
criterion by criterion, following the HealthBench scoring procedure.

> [!IMPORTANT]
> **The patient data is not in this repository.** The cases come from a private
> oncology clinic (IRB protocol CAAE 90422925.6.0000.0096) and cannot be shared. You
> can read all the code, prompts and configuration, but you cannot rerun the
> experiments end to end unless you supply your own cases in the
> [input format](#input-data-format) below. Generated outputs (`results/`, `evals/`)
> are not committed either.

## How it works

```
data/cases_stage_{1..4}.csv            your raw cases (not included)
        │  prepare_case_summaries.py
        ▼
data/case_summaries.jsonl              case summary + real clinical decision, per case
        │  generate_rubrics.py         AIRG: the rubric generator sees the real decision
        ▼
data/eval_dataset.jsonl                case summaries + rubrics (the benchmark)
        │  run_inference.py            one pipeline × one model
        ▼
results/<pipeline>/<model>.jsonl       generated recommendations
        │  run_eval.py                 LLM judge grades each rubric criterion
        ▼
evals/<pipeline>/<model>.json          scores (global, per category, per stage)
```

The first three steps are defined as [DVC](https://dvc.org) stages in
[`dvc.yaml`](dvc.yaml). Evaluation (`run_eval.py`) is **not** a DVC stage and is run
by hand.

## The seven pipelines

| Pipeline key (use with `--pipeline`) | Name in paper | What it does |
|---|---|---|
| `single_llm_zero_shot` | Baseline | One LLM, no tools |
| `single_llm_with_web_search` | WS | One LLM + web search (Parallel.ai) |
| `single_llm_with_pubmed_search` | PM | One LLM + PubMed search |
| `single_llm_with_pubmed_search_and_full_pmc_articles` | PM+PMC | One LLM + PubMed search + full-text PubMed Central articles |
| `divide_and_conquer` | D&C | An orchestrator delegates to 4 topic subagents (systemic therapy, radiotherapy, surgery, complementary exams), all with tools |
| `divide_and_conquer_with_fact_checker` | D&C+FC | D&C, then hands off to a fact-checker agent |
| `divide_and_conquer_with_subagents_auto_spawning` | D&C+SA | The orchestrator creates its own subagents as needed, then a fact checker reviews the result |

All pipelines are built with the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/).
Non-OpenAI models go through LiteLLM. PubMed search runs as a local MCP server
([`custom_mcps/pubmed_search/`](custom_mcps/pubmed_search)), started automatically by
the pipelines. Web search uses Parallel.ai: its hosted MCP server in most pipelines,
and a function tool ([`custom_tools/parallel_ai.py`](custom_tools/parallel_ai.py)) in D&C+SA.

**Models in the paper:** `gemini-2.5-flash`, `gemini-3.1-pro-preview`,
`gemini-3.5-flash`, `gpt-5.5-2026-04-23` and `claude-opus-4-8`. Because of cost, the
OpenAI and Anthropic models were run only on the baseline and on the best Google
pipeline. The exact model/pipeline pairs are listed in [`dvc.yaml`](dvc.yaml).

## Where things are

**Start here:** [`run_inference.py`](run_inference.py) → one module in
[`pipelines/`](pipelines) → its config in [`experiments/`](experiments). That path
shows how a case becomes a recommendation.

| Path | What it is |
|---|---|
| **Data preparation** | |
| [`prepare_case_summaries.py`](prepare_case_summaries.py) | Reads the per-stage CSVs and writes `data/case_summaries.jsonl` |
| [`generate_rubrics.py`](generate_rubrics.py) | AIRG rubric generation; writes `data/eval_dataset.jsonl` |
| [`agent_definitions.yaml`](agent_definitions.yaml) | Prompt and model settings of the rubric generator (`gemini/gemini-3.5-flash`, high reasoning effort) |
| `data/` | Inputs and intermediate files. Empty in the repo: CSV and JSONL files are git-ignored |
| **Running the pipelines** | |
| [`run_inference.py`](run_inference.py) | CLI: runs one pipeline with one model over the benchmark |
| [`pipelines/`](pipelines) | One module per pipeline. [`base_class.py`](pipelines/base_class.py) is the shared interface; [`__init__.py`](pipelines/__init__.py) maps pipeline keys to classes (`PIPELINE_REGISTRY`) |
| [`experiments/`](experiments) | One YAML per pipeline, with one entry per model: agent instructions, model settings, concurrency limits, prompt templates. **To change a prompt or add a model, edit these files** |
| [`custom_mcps/pubmed_search/`](custom_mcps/pubmed_search) | PubMed MCP server (`server.py`) and NCBI client (`pubmed_client.py`): article search, abstracts, full-text PMC |
| [`custom_tools/parallel_ai.py`](custom_tools/parallel_ai.py) | Web search and page fetch via Parallel.ai, as a function tool (used by D&C+SA) |
| [`mcp_utils.py`](mcp_utils.py), [`prompt_helpers.py`](prompt_helpers.py), [`custom_error_handlers.py`](custom_error_handlers.py) | Helpers for MCP wiring, prompt building, and retries |
| **Evaluation** | |
| [`run_eval.py`](run_eval.py) | CLI: grades the results of one pipeline/model against the rubrics |
| [`evaluator.py`](evaluator.py) | `AsyncGeminiEvaluator`: the LLM judge, HealthBench scoring, per-category scores and bootstrap uncertainty |
| [`data_models.py`](data_models.py) | Pydantic schemas used everywhere: `Rubric`, `RubricTag`, `EvaluationEntry`, `EvaluationMetrics` |
| [`dataset.py`](dataset.py) | `Dataset`: list-like loader for the JSONL files |
| **Analysis** | |
| [`plots.py`](plots.py) | Plotting functions (scatter, bar, radar) used to draw the paper's figures. It is a library; it has no `main` |
| [`run_eval_dataset_eda.py`](run_eval_dataset_eda.py) | Descriptive statistics of the benchmark (rubrics per case, per category, per stage) |
| [`assets/`](assets) | Figures (`.png`) and tables (`.tex`) as they appear in the paper |
| [`estimated_costs.md`](estimated_costs.md) | Estimated API cost of each pipeline for GPT-5.5 and Claude Opus 4.8 |
| **Validation** | |
| [`validation/`](validation) | Checks that the rubrics and the LLM judge can be trusted: the blinded oncologist review and the judge reliability study. See [`validation/README.md`](validation/README.md). Aggregate results are in [`validation/results/`](validation/results); the review workbooks and outputs contain patient data and are git-ignored |
| **Project** | |
| [`pyproject.toml`](pyproject.toml), `uv.lock` | Dependencies (Python ≥ 3.12, managed with [uv](https://docs.astral.sh/uv/)) |
| [`dvc.yaml`](dvc.yaml), `dvc.lock` | DVC pipeline |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and the dependencies:

   ```bash
   uv sync
   ```

   This creates `.venv/`. The PubMed MCP server is started with the same Python
   interpreter that runs the pipeline, so it works on Windows, macOS and Linux.

2. Create a `.env` file in the repository root. It is read automatically and is
   git-ignored.

   ```bash
   GEMINI_API_KEY=...       # Gemini models, the rubric generator and the LLM judge
   OPENAI_API_KEY=...       # only for gpt-* models
   ANTHROPIC_API_KEY=...    # only for anthropic/* models
   PARALLEL_API_KEY=...     # web search (WS, D&C pipelines, rubric generation)
   NCBI_API_KEY=...         # PubMed; optional but raises the rate limit
   NCBI_EMAIL=...           # contact email NCBI asks API users to send
   ```

   Optional rate-limit settings: `NCBI_RATE_LIMIT_RPS`, `NCBI_MAX_RETRIES`,
   `WEB_SEARCH_MAX_CALLS_PER_MINUTE`, `WEB_SEARCH_MAX_RETRIES`.

## Input data format

To run the code on your own cases, put four files in `data/`:
`cases_stage_1.csv` … `cases_stage_4.csv`. The stage is taken from the file name.
Each file needs two columns:

| Column | Content |
|---|---|
| `ID PACIENTE` | Patient ID (rows without one are dropped) |
| `SUMARIZADO COMPLETO` | The case summary, then a line `---`, then the real clinical decision |

The text before `---` is what the evaluated systems see. The text after it is the
reference decision that only the rubric generator sees.

## Usage

Run each command with `uv run` (or activate `.venv` first).

**Try one pipeline on a few cases first.** `--limit-to` caps the number of cases:

```bash
uv run python run_inference.py \
  --pipeline single_llm_zero_shot \
  --model gemini/gemini-2.5-flash \
  --limit-to 3
```

**Run one pipeline/model over the full benchmark:**

```bash
uv run python run_inference.py \
  --pipeline divide_and_conquer_with_subagents_auto_spawning \
  --model anthropic/claude-opus-4-8 \
  --save-steps 5
```

- `--model` must match a model listed in `experiments/<pipeline>.yaml`. Use the
  LiteLLM name, e.g. `gemini/gemini-2.5-flash`, `anthropic/claude-opus-4-8`, or
  `gpt-5.5-2026-04-23` (OpenAI models have no prefix). If it does not match, the
  error message lists the available models.
- Results go to `results/<pipeline>/<model>.jsonl`, with `/` in the model name
  replaced by `-` (e.g. `anthropic-claude-opus-4-8.jsonl`).
- Runs resume: if that file exists, cases already done are kept and skipped.
  `--save-steps N` writes to disk every N cases.

**Grade the results:**

```bash
uv run python run_eval.py \
  --pipeline divide_and_conquer_with_subagents_auto_spawning \
  --model anthropic/claude-opus-4-8 \
  --grader-model gemini-2.5-flash
```

The judge must be a Gemini model, given without the `gemini/` prefix
(`gemini-2.5-flash` is the default and was used in the paper). Scores are written to
`evals/<pipeline>/<model>.json`, together with the grader settings and the model
version the API reported. The paper used provider defaults. `--grader-temperature`,
`--grader-seed` and `--grader-thinking-budget` override them.

**Run everything with DVC:**

```bash
uv run dvc repro
```

This prepares the data, generates the rubrics and runs **every** pipeline × model
pair in `dvc.yaml`. That costs hundreds of US dollars in API calls (see
[`estimated_costs.md`](estimated_costs.md)). It does not run the evaluation. To run a
single stage, use `uv run dvc repro <stage>`, e.g. `uv run dvc repro generate_rubrics`.

## Method summary

1. **Cases.** 72 histologically confirmed invasive breast cancer cases treated in
   2023–2025, reviewed by medical students under physician supervision and written up
   as a case summary plus the decision actually made for the patient.
2. **AIRG rubrics.** For each case, an LLM with web and PubMed search receives the
   case summary *and* the real decision, and writes criteria in four categories:
   systemic therapy, radiotherapy, surgery and complementary exams. Each criterion has
   positive or negative points. The evaluated systems see only the case summary.
3. **Inference.** Each pipeline × model writes a recommendation for each case.
4. **Scoring.** The LLM judge decides, for each criterion separately, whether the
   response meets it. A case's score is the points earned divided by the maximum
   positive points. Scores are averaged over cases and clipped to [0, 1], with
   bootstrap uncertainty, and also reported per rubric category and per stage.
5. **Validation.** A blinded breast oncologist reviewed the AIRG criteria and graded
   responses for 35 cases, so the rubrics and the LLM judge could be checked against
   an expert. The judge was also re-run on a subset (repeated grading, plus two
   judges from other providers) to measure consistency. Code in
   [`validation/`](validation).
6. **Error analysis.** A breast oncologist manually reviewed a sample of responses
   from a top-performing system to describe clinically relevant failure modes.

## Citation

If you use this code, please cite the paper (metadata also in
[`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{dealmeida2026agenticsystemsbreastcancer,
      title={Agentic systems for breast cancer treatment recommendations},
      author={Vinicius Anjos de Almeida and Nícolas Henrique Borges and Leonardo Vicenzi and Helena Kociolek and Sarah Miriã de Castro Rocha and Frederico Nassif Gomes and Júlia Cristina Ferreira Ribeiro and Lucas Emanuel Silva e Oliveira},
      year={2026},
      eprint={2607.12051},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.12051},
}
```
