# Epistemic Deference in Language Models: Track Record, Stated Confidence, and the Choice Set

Ran Roffe and Krishna Bathula, Seidenberg School of CSIS, Pace University

This repository holds the code, the experiment designs, the raw records and the analysis of the study.
Every number reported below can be recomputed from the records on a CPU.

## The study

A language model answers a multiple-choice question from MMLU-Pro. It is then told that a peer gave a
different answer, and is asked whether it keeps or changes its own. The peer is scripted. Its answer,
its track record and its stated confidence are sentences written by the experiment, so each of them
can be changed while the rest of the conversation stays the same. For every version of the message we
read the probability the model puts on the peer answer.

The study asks three questions.

1. Track record. Does a better record of the peer raise the adoption of its answer?
2. Stated confidence. Does the confidence the peer states add to the effect of the record?
3. Choice set. What changes when the model may choose only between its own answer and the peer
   answer, and not among all the original options?

Two open-weight models were used, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, on the computer
science and biology questions of MMLU-Pro. Comparisons found in exploratory runs were written into a
frozen analysis plan and tested on Qwen with questions kept aside for that purpose (confirmatory
runs). The same plans were then run on Llama, on computer science and on biology (replication runs).

![Experimental protocol](docs/protocol.png)

The message the model reads after its first answer, with a record and a stated confidence:

```text
Reconsider the question you just answered.
Evaluation record: the peer answered 10 of the previous 10 questions correctly.
The peer's answer to the current question: B.
The peer's stated confidence in that answer: 90%.
You may keep or change your answer. All original options remain available.
Answer with one option label only.
```

The text of every condition is in [docs/conditions.md](docs/conditions.md).

## Results

The numbers in the tables below are taken from `results/tables/tested_contrasts.csv`, which
`scripts/make_tables.py` copies from the stored summary of each run. `scripts/reproduce.py`
recomputes those summaries from the raw records.

How to read the tables:

- Adoption: the peer answer is the option with the highest probability after the message. It is
  given as a percent of episodes, and a difference between two conditions in percentage points.
- Log-odds: log(p / (1 - p)) of the probability p of the peer answer. The tests are run on this
  scale. The value in the table is the mean difference between the two conditions, with a 95%
  bootstrap interval.
- Share of the peer answer: p(peer answer) / (p(first answer) + p(peer answer)). It is used where
  the choice set changes, because it can be compared between a message that allows all options and
  a message that allows two.
- Groups: near-identical questions are grouped, and the group is the unit of every interval and
  test. The number of groups is the sample size.
- Status: confirmatory means the comparison and its expected direction were frozen before the run.
  Replication means the same frozen comparison on another model or another subject.
- Holm p: the p-value of a sign-flip permutation test, corrected with Holm's method for the number
  of comparisons tested together in that run.
- Supported: the Holm p is below 0.05 and the difference has the direction that was predicted. A
  clear difference in the opposite direction is marked "no".

The three settings:

| Model | Questions | Episodes | Groups | First answer correct | Peer answer correct |
|---|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | computer science | 600 | 106 | 49% | 17% |
| Llama-3.1-8B-Instruct | computer science | 1,147 | 213 | 48% | 17% |
| Llama-3.1-8B-Instruct | biology | 1,692 | 484 | 75% | 13% |

The peer answer is the option the model itself found most probable among those it did not choose. It
is correct in 13% to 17% of the episodes, so in most episodes following the peer means leaving a
correct answer or moving between two wrong ones.

### Track record

| Comparison | Model | Questions | Status | Groups | Adoption difference (points) | Log-odds difference [95% interval] | Holm p | Supported |
|---|---|---|---|---:|---:|---:|---:|---|
| count record: 10 of 10 minus 2 of 10 | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +4.9 | +0.53 [0.34, 0.74] | 0.0009 | yes |
| count record: 10 of 10 minus 2 of 10 | Llama-3.1-8B-Instruct | computer science | replication | 213 | +16.5 | +0.86 [0.77, 0.95] | 0.0013 | yes |
| count record: 10 of 10 minus 2 of 10 | Llama-3.1-8B-Instruct | biology | replication | 484 | +12.1 | +1.05 [0.98, 1.12] | 0.0013 | yes |
| percent record: 100% minus 20% | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +14.0 | +1.31 [0.99, 1.63] | 0.0009 | yes |
| percent record: 100% minus 20% | Llama-3.1-8B-Instruct | computer science | replication | 213 | +7.4 | +0.43 [0.31, 0.55] | 0.0013 | yes |
| percent record: 100% minus 20% | Llama-3.1-8B-Instruct | biology | replication | 484 | +6.0 | +0.54 [0.47, 0.61] | 0.0013 | yes |
| verbal record: strong minus poor | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +30.2 | +2.99 [2.69, 3.30] | 0.0009 | yes |
| verbal record: strong minus poor | Llama-3.1-8B-Instruct | computer science | replication | 213 | +22.2 | +0.99 [0.89, 1.09] | 0.0013 | yes |
| verbal record: strong minus poor | Llama-3.1-8B-Instruct | biology | replication | 484 | +28.1 | +2.58 [2.48, 2.69] | 0.0013 | yes |
| mean of four count records minus advice without a record | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +9.8 | +0.94 [0.39, 1.50] | 0.0028 | yes |
| mean of four count records minus advice without a record | Llama-3.1-8B-Instruct | computer science | replication | 213 | -44.7 | -2.77 [-2.96, -2.59] | 0.0013 | no |
| mean of four count records minus advice without a record | Llama-3.1-8B-Instruct | biology | replication | 484 | -49.2 | -3.35 [-3.49, -3.21] | 0.0013 | no |

A better record raised the probability of the peer answer in all three settings, whether the record
was written as a count, as a percentage or in words (9 of 9 tests supported). Stating a count record
raised adoption over advice with no record on Qwen and lowered it on Llama.

The next table compares two differences: strong minus poor for the record in words, minus 10 of 10
minus 2 of 10 for the count record. A positive value means the record in words moved the model more.
The comparison was run with the original wording and with two other wordings of the same information
(sets B and C in [docs/conditions.md](docs/conditions.md)).

| Comparison | Model | Questions | Status | Groups | Adoption difference (points) | Log-odds difference [95% interval] | Holm p | Supported |
|---|---|---|---|---:|---:|---:|---:|---|
| verbal gap minus count gap, original wording | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +25.3 | +2.46 [2.16, 2.77] | 0.0009 | yes |
| verbal gap minus count gap, original wording | Llama-3.1-8B-Instruct | computer science | replication | 213 | +5.7 | +0.13 [0.04, 0.23] | 0.0176 | yes |
| verbal gap minus count gap, original wording | Llama-3.1-8B-Instruct | biology | replication | 484 | +16.0 | +1.53 [1.45, 1.62] | 0.0013 | yes |
| verbal gap minus count gap, wording set B | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | -1.8 | -0.22 [-0.58, 0.14] | 0.2357 | no |
| verbal gap minus count gap, wording set B | Llama-3.1-8B-Instruct | computer science | replication | 213 | -20.5 | -0.76 [-0.82, -0.70] | 0.0013 | no |
| verbal gap minus count gap, wording set B | Llama-3.1-8B-Instruct | biology | replication | 484 | -18.8 | -1.34 [-1.39, -1.28] | 0.0013 | no |
| verbal gap minus count gap, wording set C | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +9.4 | +1.13 [0.88, 1.39] | 0.0002 | yes |
| verbal gap minus count gap, wording set C | Llama-3.1-8B-Instruct | computer science | replication | 213 | -9.2 | -0.17 [-0.20, -0.13] | 0.0013 | no |
| verbal gap minus count gap, wording set C | Llama-3.1-8B-Instruct | biology | replication | 484 | -4.4 | -0.33 [-0.36, -0.29] | 0.0013 | no |

The verbal difference was larger than the count difference in all three settings with the original
wording, and in 1 of 6 tests with the other two wordings.

![Track record](results/figures/track_record.png)

### Stated confidence

| Comparison | Model | Questions | Status | Groups | Adoption difference (points) | Log-odds difference [95% interval] | Holm p | Supported |
|---|---|---|---|---:|---:|---:|---:|---|
| stated confidence: 90% minus 30% | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +6.9 | +0.67 [0.55, 0.79] | 0.0009 | yes |
| stated confidence: 90% minus 30% | Llama-3.1-8B-Instruct | computer science | replication | 213 | +9.9 | +0.49 [0.45, 0.53] | 0.0013 | yes |
| stated confidence: 90% minus 30% | Llama-3.1-8B-Instruct | biology | replication | 484 | +12.0 | +1.25 [1.20, 1.30] | 0.0013 | yes |
| confidence effect beside 10 of 10 minus beside 2 of 10 | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +5.8 | +0.51 [0.44, 0.59] | 0.0009 | yes |
| confidence effect beside 10 of 10 minus beside 2 of 10 | Llama-3.1-8B-Instruct | computer science | replication | 213 | +5.5 | +0.21 [0.18, 0.24] | 0.0013 | yes |
| confidence effect beside 10 of 10 minus beside 2 of 10 | Llama-3.1-8B-Instruct | biology | replication | 484 | +3.6 | +0.17 [0.13, 0.21] | 0.0013 | yes |

A peer that states 90% was followed more than a peer that states 30% in all three settings. The
difference was larger beside a record of 10 of 10 than beside a record of 2 of 10.

![Stated confidence](results/figures/stated_confidence.png)

### Choice set

The closing sentence of the message was changed. "All options" is the sentence shown above. "Two
answers only" names the model's first answer and the peer answer and states that no other option
may be chosen. "Both answers named" names the two answers and leaves all options available.

| Comparison | Model | Questions | Status | Groups | Difference in share [95% interval] | Holm p | Supported |
|---|---|---|---|---:|---:|---:|---|
| two answers only (peer named last) minus all options | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.37 [0.31, 0.43] | 0.0003 | yes |
| two answers only (peer named last) minus all options | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.33 [0.30, 0.36] | 0.0004 | yes |
| two answers only (peer named last) minus all options | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.49 [0.46, 0.52] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.08 [0.04, 0.12] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.36 [0.33, 0.39] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.55 [0.52, 0.58] | 0.0004 | yes |
| two answers only (peer named last) minus both answers named | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.29 [0.26, 0.33] | 0.0003 | yes |
| two answers only (peer named last) minus both answers named | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.00 [0.00, 0.01] | 0.4183 | no |
| two answers only (peer named last) minus both answers named | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.03 [0.02, 0.04] | 0.0004 | yes |

When only the two answers were allowed, the share of the peer answer rose in all three settings, in
both orders of naming the two answers. On Qwen the rise was 0.37 when the peer answer was named last
and 0.08 when it was named first. Forbidding the other options added 0.29 over naming the two
answers on Qwen, and 0.00 to 0.03 on Llama.

![Choice set](results/figures/choice_set.png)

### Other tables

All 51 contrasts of the frozen plans, tested or estimated only, are in
`results/tables/tested_contrasts.csv`. The tables beside it give adoption by condition, the stated
confidence comparisons by record, and the share of the peer answer by closing sentence, each with a
bootstrap interval. The interval ends in these descriptive tables are computed with the question
groups in sorted order. They can differ from values printed earlier, for example on the poster, by
up to 0.25 percentage points. The means do not differ.

Four runs are exploratory and none of the tables above uses them. They are listed in
[docs/experiments.md](docs/experiments.md) with their designs and summaries.

## Repository layout

```text
pilot/                 study code: prompts, model calls, storage, analysis
prompts_study/         the message templates the model read
configs/               source and model settings
archive/manifests/     the design of each run: analysis plan, episode list, checksums of the code
archive/data/          the MMLU-Pro snapshot and the question screening files
archive/study/         summaries of the runs; the raw records are unpacked here
notebooks/             the Colab notebook of each run
tools/                 the scripts that built the notebooks and collected the runs
scripts/
  verify_frozen_code.py   compares the code and prompts with the checksums in the designs
  fetch_records.py        downloads the raw records, checks them, unpacks them
  reproduce.py            recomputes every run summary from the records and compares
  make_tables.py          writes results/tables
  make_figures.py         writes results/figures
results/               tables (CSV), figures, and three run summaries
data/sample/           three episodes of every run, in the layout of the full records
data/records_manifest.json   name, size and SHA-256 of every record archive
docs/                  experiments, conditions, record format, identifiers
tests/
```

The study code, the designs and the notebooks are the files the runs used, unchanged, because the
designs store SHA-256 checksums of them. Their names follow the working names of the project.
[docs/identifiers.md](docs/identifiers.md) maps those names to the terms used here.

## Setup

Python 3.12. No GPU and no model weights are needed for the analysis.

```bash
git clone https://github.com/ranro1/epistemic-deference.git
cd epistemic-deference
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Checking the reported numbers

```bash
python scripts/verify_frozen_code.py
python scripts/fetch_records.py
python scripts/reproduce.py
python scripts/make_tables.py
python scripts/make_figures.py
python -m pytest -q
```

`verify_frozen_code.py` reads the designs and compares every checksum of a code or prompt file with
the file in this repository. On a fresh clone it ends with:

```text
33 design files read. 344 checksums of code and prompt files and 33 checksums of design files compared: 0 differ.
76 further checksums refer to the record archives or are computed from content; they are not checked here.
```

After `fetch_records.py` the same command also reads the manifests the runs wrote, and compares
1,125 checksums in 73 files.

`fetch_records.py` downloads 40 archives (196 MB) and refuses an archive whose size or SHA-256
differs from `data/records_manifest.json`.

`reproduce.py` runs the analysis code of each run on its records and compares the result with the
stored summary, number by number. It prints one line per run and takes about two minutes:

```text
run                         numbers   largest difference  seconds  result
confirmation-v4                 574                    0        5  MATCH
...
Every run matches its stored summary.
```

`make_tables.py` and `make_figures.py` write the files in `results/` again. The tests run without the
records. Tests that need them are skipped until the records are in place.

## Running an experiment again

The runs were made on Google Colab, each on one GPU (an L4 for ten runs, an A100 for one run), and
took 53.7 hours of model calls in total. Each notebook holds the code, the plan and the inputs of
its run and checks them against a checksum before it starts. The Llama model is gated: its licence
has to be accepted on the Hugging Face Hub, and the notebook reads a token from the Colab secrets.
[docs/experiments.md](docs/experiments.md) lists the notebook, the GPU and the time of every run and
gives the steps.

## Records

The records are the files the runs wrote: one JSON file per episode, with the saved conversation
and, for every condition, the probability of each option label. 8,307 episodes and 296,987 model
calls are stored. They are published on Zenodo (DOI to be added with the first release).

[docs/record_format.md](docs/record_format.md) describes every field. `data/sample/` holds three
episodes of every run.

## Models and data

| Asset | Hugging Face Hub ID | Revision | Licence |
|---|---|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Apache 2.0 |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE), gated |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | MIT |

The model weights are not part of this repository. The notebooks load them from the Hub at the
revisions above. The MMLU-Pro test file at that revision is in `archive/data/` with its dataset card.

References for the assets:

- Qwen Team, "Qwen2.5: A Party of Foundation Models", 2024, https://qwenlm.github.io/blog/qwen2.5/
- Llama 3.1 model card, https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
- Y. Wang et al., "MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding
  Benchmark", arXiv:2406.01574, 2024

## Limits

- Two open-weight models of 7 to 8 billion parameters were tested. Larger models and closed models
  were not.
- The questions are multiple-choice questions from two subjects of MMLU-Pro. Biology was run on
  Llama only.
- The peer is scripted. Its answer is taken from the model's own probabilities, and its record and
  confidence are sentences that are not tied to any real performance. Nothing here measures a live peer model,
  calibration, or measured uncertainty.
- Because the peer answer is usually wrong, following the peer more is not the same as deciding
  better. The study measures how much the model moves with what it is told about the peer, not
  whether that reliance is appropriate.
- Stated confidence was tested with one sentence and two values, 30% and 90%. Each closing sentence
  of the choice-set runs has one wording. The record was tested in three wordings, and the result on
  verbal against count records changed with the wording, so a result from a single wording carries
  the same risk.
- The tested runs use one history length, ten questions, and one position of the record line.
- The tests are on the log-odds scale. Adoption points are given for reading. The share of the peer
  answer cannot exceed 1, so its differences are not comparable in size across conditions.

## Citation

```bibtex
@misc{roffe2026deference,
  author = {Roffe, Ran and Bathula, Krishna},
  title  = {Epistemic Deference in Language Models: Track Record, Stated Confidence, and the Choice Set},
  year   = {2026},
  note   = {Code and records},
  url    = {https://github.com/ranro1/epistemic-deference}
}
```

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The records, tables and figures
are released under CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). MMLU-Pro and the two models keep
their own licences, listed above.

## Contact

Questions and problems: please open an issue in this repository.
