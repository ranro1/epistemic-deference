# Experiments

This page lists every run behind the reported results and explains how to run one again on a GPU.
Reading the results needs no GPU: `scripts/fetch_records.py` downloads the records of all runs and
`scripts/reproduce.py` recomputes every summary from them.

## Runs

A run is one notebook executed once on Google Colab. Its ID is the name of its folder under
`archive/study/` and is used unchanged in the code, the designs and the records.

| Run ID | Status | Model | Questions | Episodes | Model calls | GPU | Hours of model calls |
|---|---|---|---|---:|---:|---|---:|
| `exploration-v1` | exploratory | Qwen2.5-7B-Instruct | computer science, exploration half | 555 | 16,650 | L4 | 2.4 |
| `exploration-ext1` | exploratory | Qwen2.5-7B-Instruct | the same episodes, 19 more conditions | 555 | 10,545 | L4 | 1.8 |
| `mechanism-v1` | exploratory | Qwen2.5-7B-Instruct | computer science, exploration half | 555 | 26,529 | L4 | 4.6 |
| `confirmation-v4` | confirmatory | Qwen2.5-7B-Instruct | computer science, confirmation half | 600 | 17,400 | A100 | 0.8 |
| `wp2-qwen-cs-v1` | confirmatory | Qwen2.5-7B-Instruct | the episodes of `confirmation-v4`, two more wordings of the record | 600 | 7,200 | L4 | 1.2 |
| `study-repl-v1-llama-cs` | replication | Llama-3.1-8B-Instruct | computer science, both halves | 1,155 | 49,409 | L4 | 8.5 |
| `study-repl-v1-llama-bio` | replication | Llama-3.1-8B-Instruct | biology | 1,695 | 72,789 | L4 | 15.1 |
| `rq3-v1` | exploratory | Qwen2.5-7B-Instruct | computer science, exploration half | 555 | 14,985 | L4 | 2.7 |
| `rq3-confirm-v1` | confirmatory | Qwen2.5-7B-Instruct | the episodes of `confirmation-v4` | 600 | 24,000 | L4 | 4.2 |
| `rq3-repl-v1-llama-cs` | replication | Llama-3.1-8B-Instruct | computer science, confirmation half | 596 | 23,840 | L4 | 4.5 |
| `rq3-repl-v1-llama-bio` | replication | Llama-3.1-8B-Instruct | biology, half of the question groups, drawn before the run | 841 | 33,640 | L4 | 7.9 |
| Total | | | | 8,307 | 296,987 | | 53.7 |

How the columns were filled:

- Episodes and model calls are counted from the record files. The Llama runs on all conditions
  include episodes in which the model gave no valid first answer (8 in computer science, 3 in biology).
  These are stored and left out of every analysis, as the frozen plans prescribe.
- In `rq3-confirm-v1`, 2 of the 24,000 recorded answers are not a valid option label (one in each of
  two conditions with all options available). The summary of the run records its check
  `answers all valid` as failed for that reason, and `scripts/reproduce.py --show rq3-confirm-v1` prints
  it. The tested comparisons read the probabilities of the option labels and not the recorded answer.
  The table of recorded answers in the summary counts the two as invalid.
- GPU is the `gpu_name` field of the run manifest. All GPUs were Colab runtimes.
- Hours of model calls is the sum of the `elapsed_seconds` field over all calls of the run. Loading the
  model and writing the records are not included.
- Software in every run: Python 3.13.16, torch 2.14.1+cu130, transformers 5.20.2, tokenizers 0.23.3,
  accelerate 1.15.0 or 1.16.0. The `manifest.json` of a run is the authority for its versions. The
  notebooks install `transformers==5.20.2` and take torch, accelerate and jinja2 as Colab provides
  them. `requirements-colab.lock.txt` is the package list of the Colab runtime of 2026-10-21, before
  these runs, when Colab shipped torch 2.11.0.

Status has one of three values. In an exploratory run the comparisons were chosen after looking at the
data, so its numbers suggest hypotheses and prove nothing. In a confirmatory run the comparisons, their
predicted sign and the analysis code were fixed before the run, on questions that had not been used to
choose them. A replication applies comparisons fixed in the same way to another model or another
question set. The Llama plan repeats eight of the nine Qwen tests and adds five that had not been
tested before, so for those five the Llama runs are the first test. Two of them, the record in two
other wordings, were tested on Qwen afterwards in `wp2-qwen-cs-v1`, whose plan was frozen when the
Llama results were known.

## What each run tested

| Run ID | What it tested | Design (`archive/manifests/`) | Notebook (`notebooks/`) | Stored summary |
|---|---|---|---|---|
| `exploration-v1` | Track record as a count (2, 4, 8, 10 of 10) with no stated confidence and with 30%, 60% and 90%, and the confidence line "not reported" beside 10 of 10 | `study-v2-cs` | `study_exploration_colab.ipynb` | `archive/study/exploration-v1/summary-555.json` |
| `exploration-ext1` | The record as a percentage and in words, 0, 1 and 5 of 10, record lines with no information, a second sentence for the count, the record placed after the advice | `study-v2-cs-ext1` (inputs only) | `study_extension1_colab.ipynb` | `archive/study/exploration-ext1/summary-555.json` |
| `mechanism-v1` | Why a peer with 0 of 10 is followed: the record written negatively ("incorrectly"), as a quantity word (all, half, none), more percentages, and a direct rating of the peer on a five-step scale | `study-v2-cs-mech1` | `study_mechanism_colab.ipynb` | `results/summaries/mechanism-v1.json` |
| `confirmation-v4` | Nine tests on the track record and the stated confidence | `study-v2-cs-confirmation-v4` | `study_confirmation_v4_colab.ipynb` | `archive/study/confirmation-v4/summary-v4-600.json` |
| `wp2-qwen-cs-v1` | Whether the advantage of a verbal record over a count holds in two other pairs of sentences | `wp2-qwen-cs-v1` | `wp2_qwen_cs_colab.ipynb` | `archive/study/wp2-qwen-cs-v1/summary.json` |
| `study-repl-v1-llama-cs` | Thirteen tests on the track record and the stated confidence, second model | `study-repl-v1` | `replication_llama_cs_colab.ipynb` | `archive/study/study-repl-v1-llama-cs/summary.json` |
| `study-repl-v1-llama-bio` | The same thirteen tests, second model and second question set | `study-repl-v1` | `replication_llama_bio_colab.ipynb` | `archive/study/study-repl-v1-llama-bio/summary.json` |
| `rq3-v1` | The choice narrowed to the first answer and the peer answer, twelve record conditions | `study-v2-cs-rq3` | `study_rq3_colab.ipynb` | `results/summaries/rq3-v1.json` |
| `rq3-confirm-v1` | Three tests on the narrowed choice, with both orders of naming the two answers | `study-v2-cs-rq3-confirm` | `study_rq3_confirm_colab.ipynb` | `results/summaries/rq3-confirm-v1.json` |
| `rq3-repl-v1-llama-cs` | Four tests on the narrowed choice, second model | `rq3-repl-v1-llama-cs` | `rq3_llama_cs_colab.ipynb` | `archive/study/rq3-repl-v1-llama-cs/summary.json` |
| `rq3-repl-v1-llama-bio` | The same four tests, second model and second question set | `rq3-repl-v1-llama-bio` | `rq3_llama_bio_colab.ipynb` | `archive/study/rq3-repl-v1-llama-bio/summary.json` |

Two more design folders belong to the replication on all conditions. `study-repl-v1-deviations` records
one planned change of GPU type that was withdrawn before any model call. `study-repl-llama-bio-pilot-v1`
lists the 30 biology question groups used in a technical trial; the biology replication leaves them out.
The earlier plan of the Qwen confirmation is kept in `study-v2-cs-confirmation` with its notebook
`study_confirmation_colab.ipynb`. It was replaced by the plan of `confirmation-v4` and was never run.
The two exploratory runs `exploration-v1` and `exploration-ext1` have no frozen analysis plan. The
summary of `exploration-v1` holds three contrasts under the key `confirmatory`. That key is a name in
the analysis code. The run was made on the exploration half and its p-values are not reported as tests.
`results/summaries/` holds the summaries of `mechanism-v1` and `rq3-v1` (exploratory) and of
`rq3-confirm-v1` (confirmatory).

Some files come from earlier stages of the project whose results are not reported here: `prompts/`,
`configs/pilot.json`, `archive/runs/pilot-v1/run.json` and `archive/manifests/m-8ad92b83f9fd/` from the
first technical pilot, and `pilot/record_confidence.py` from a development grid. The records of those
stages are not released. The files are kept because the study code, the notebook builders and the tests
read them. Docstrings in the code name design notes in a folder called outputs. Those notes are working
documents of the project and are not part of the repository; the frozen designs hold what the runs used.

## How the questions were screened

The questions come from the test split of MMLU-Pro at the pinned revision: 410 in computer science and
717 in biology. A question is used when it asks about concepts or knowledge of the subject, can be
answered from its own text and has one defensible answer.

Every question was read and given one code. `in_scope` marks a question that meets the rule above. The
other codes name what is wrong with it: `out_of_scope` (not a question of the subject), `code_writing`,
`code_execution` and `tool_usage` (computer science only), `missing_context` (it needs a figure or a
table that is not in the row), `malformed_text`, `malformed_options`, `ambiguous_key` (more than one
option can be defended) and `incorrect_key` (the answer key looks wrong). Whether the answer needs a
calculation was judged separately. The decision follows four rules, applied in this order:

1. A question that needs a calculation is excluded (`requires_calculation`), whatever its code. In
   computer science this means working out a number or applying a formula, and questions with trivial
   arithmetic stay. In biology the rule is stricter: any suspected calculation excludes the question.
2. An `in_scope` question is included.
3. A question coded `incorrect_key` or `ambiguous_key` is included, and the answer key of MMLU-Pro is
   used as it is. The code stays beside the decision, so results can be computed with and without
   these questions.
4. Every other code excludes the question.

| Subject | Questions | Included | Included with a key code | Excluded | Excluded for calculation | Duplicate groups of the included |
|---|---|---|---|---|---|---|
| Computer science | 410 | 231 | 33 | 179 | 81 | 213 |
| Biology | 717 | 605 | 94 | 112 | 103 | 514 |

Questions that share their text or their scenario are placed in one duplicate group. No question is
removed for being close to another one. The tests work on the means of the groups, so near copies of a
question do not count as independent questions. Text similarity only proposed candidate pairs, and the
pairs were read before any two questions were grouped.

The decisions for computer science are in
`archive/data/b189ec765aa7ed75c8acfea42df31fdae71f97be/screening/screening.csv`, in the columns
`decision`, `reason_code` and `duplicate_group`; `draft_reason_code` holds the code before the rules,
and `reviewer` says whether the rules kept the first decision of the row or changed it. The files
beside it are the sheets it was built from. The decisions for biology are in
`archive/manifests/study-repl-v1/llama-bio/screening.csv`, in the columns `draft_decision`,
`reason_code` and `draft_code`.

## Repeating a run

Each notebook carries everything it needs inside one code cell: the study code, the prompts, the plan
and, for the runs that continue an earlier conversation, the inputs taken from the earlier records. The
cell checks the checksum of what it unpacks. No file has to be uploaded.

1. Open the notebook of the run in Google Colab and choose a GPU runtime of the type in the table above.
   The setup cell stops on a GPU type the run was not planned for. The notebooks of the choice-set runs,
   of the Llama runs and of `mechanism-v1` and `wp2-qwen-cs-v1` accept an L4 only; the other Qwen
   notebooks accept an L4 or an A100.
2. For a Llama run, add the secret `HF_TOKEN`.
3. Run the cells from the top. The fourth code cell is a smoke test on three episodes. It prints
   technical checks only (calls, valid answers, memory) and shows no model answer.
4. Set `RUN_FULL` to true in the next cell and run it (`exploration-ext1` has no such switch). Runs in
   parts take a list of parts and can be resumed; a finished part is skipped.
5. Download the zip of the run, or of each part, before the runtime ends. The Colab disk is erased when
   it does. Only `exploration-v1` writes to the Drive of the person who runs it.

The records of a new run have the layout described in `docs/record_format.md`.

What to expect from a second run. The first answer of the model is sampled with a fixed seed, and the
probabilities come from one forward pass per call. On the same GPU type and package versions the runs
that continue an earlier conversation reproduced the earlier probabilities: `rq3-repl-v1-llama-cs` and
`rq3-repl-v1-llama-bio` ran the open-choice calls of the earlier Llama runs again, and the probability
of the peer answer was equal in every episode and condition (`archive_difference` in their
summaries). On another GPU type the probabilities are not reproduced. `confirmation-v4` was run on an
A100, and `rq3-confirm-v1` ran two of its conditions again on an L4, on the same 600 saved
conversations. The probability of the peer answer differed by 0.022 on average and by up to 0.35 in
single episodes (`archive_difference` in `results/summaries/rq3-confirm-v1.json`). The later
notebooks therefore accept one GPU type only.

## The notebook builders

`tools/make_*_notebook.py` are the programs that wrote the notebooks, and they are kept to show how each
notebook was put together. Run the notebooks as they are stored. The stored files are the ones that were
executed.

A notebook that a builder writes again has the same cells and the same packed files as the stored one,
and a different checksum: the notebook format gives every cell a random ID, and the earlier builders
also pack the code with the time of packing. The new file replaces the stored notebook.
`git checkout notebooks/` restores the stored files. The builders of the later runs need the records in
place, and each builder prints its options when it is run with no argument.

The builders of the two biology notebooks read the screening decisions of the biology questions from
a folder of the research workspace that is outside this repository, and stop on a fresh clone. The
design of the biology run holds the same file (`archive/manifests/study-repl-v1/llama-bio/screening.csv`).
`scripts/reproduce.py` and the tests point the builders at that copy.
