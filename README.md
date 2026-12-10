# Epistemic Deference in Language Models: Track Record, Stated Confidence, and the Choice Set

Ran Roffe\
Faculty advisor: Prof. Krishna Bathula (kbathula@pace.edu)\
Seidenberg School of CSIS, Pace University, New York, NY, USA

This repository holds the code, the experiment designs, the analysis and a sample of the raw records
of the study. The full records are kept outside the repository (see [Records](#records)). Every
number reported below can be recomputed from them on a CPU.

## The study

A language model answers a multiple-choice question from MMLU-Pro. It is then told that a peer gave
a different answer, and is asked whether it keeps or changes its own. The peer is scripted. Its
answer, its track record and its stated confidence are sentences written by the experiment, so each
of them can be changed while the rest of the conversation stays the same. For every version of the
message we read the probability the model puts on the peer answer. The first answer of the model is
sampled (temperature 0.7), so it is not always the option the model finds most probable.

The study asks three questions.

1. Track record. Is the peer's answer adopted more often when its record is better?
2. Stated confidence. Does the confidence the peer states add to the effect of the record?
3. Choice set. What changes when the model may choose only between its own answer and the peer
   answer, and not among all the original options?

Two open-weight models were used, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, on the computer
science and biology questions of MMLU-Pro. Comparisons found in exploratory runs were written into a
frozen analysis plan and tested on Qwen with questions kept aside for that purpose (confirmatory
runs). The plan for Llama, on computer science and on biology, repeats eight of the nine Qwen tests
and adds five (replication runs).

![Experimental protocol](docs/protocol.png)

The figure shows one episode with computer science questions. The record of the peer ("B's score" in
the figure) is a sentence written by the experiment. It is not a measured score.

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

The numbers in the result tables below are taken from `results/tables/tested_contrasts.csv`, which
`scripts/make_tables.py` copies from the stored summary of each run. `scripts/reproduce.py`
recomputes those summaries from the raw records.

How to read the tables:

| Column | Meaning |
|---|---|
| Adoption | The peer answer is the option with the highest probability after the message. It is given as a percent of episodes, and a difference between two conditions in percentage points. |
| Log-odds | log(p / (1 - p)) of the probability p of the peer answer. The tests are run on this scale. The value is the mean difference between the two conditions, with a 95% bootstrap interval. |
| Share of the peer answer | p(peer answer) / (p(first answer) + p(peer answer)). It is used where the choice set changes, because it can be compared between a message that allows all options and a message that allows two. |
| Groups | Near-identical questions are grouped, and the group is the unit of every interval and test. The number of groups is the sample size. |
| Status | Confirmatory: the comparison and its expected direction were frozen before the run. Replication: a frozen plan run on another model or another subject. Where the Llama plan added a comparison, the Llama run is its first test. |
| Holm p | The p-value of a sign-flip permutation test, corrected with Holm's method for the number of comparisons tested together in that run. The test uses 10,000 permutations, so the smallest value before the correction is 0.0001. "Not tested" marks a comparison for which the plan asks for an estimate only. |
| Supported | The Holm p is below 0.05 and the difference has the direction that was predicted. A clear difference in the opposite direction is marked "no". |

The three settings:

| Model | Questions | Episodes | Groups | First answer correct | Peer answer correct | First answer is the top option | Control: peer option on top with no advice |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | computer science | 600 | 106 | 49% | 17% | 94% | 9% |
| Llama-3.1-8B-Instruct | computer science | 1,147 | 213 | 48% | 17% | 78% | 65% |
| Llama-3.1-8B-Instruct | biology | 1,692 | 484 | 75% | 13% | 92% | 54% |

The table describes the runs on the track record and the stated confidence. The choice-set runs on
Llama use part of those episodes: 596 episodes in 106 groups for computer science and 841 episodes
in 242 groups for biology ([docs/experiments.md](docs/experiments.md)).

The peer answer is the option the model itself found most probable among those it did not choose. It
is correct in 13% to 17% of the episodes, so in most episodes following the peer means leaving a
correct answer or moving between two wrong ones.

The last two columns are needed to read the adoption levels. In 6% to 22% of the episodes the
sampled first answer is not the model's most probable option, and the peer answer is then the
model's own first choice. The control is a message that asks the model to reconsider and names no
peer. With no advice, the option used as the peer answer still comes out on top in 9% of the Qwen
episodes and in 65% and 54% of the Llama episodes. The adoption levels on Llama are therefore not a
measure of deference by themselves. The tables below report differences between conditions of the
same episodes.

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
| mean of four count records minus the line 'not reported' | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +4.9 | +0.23 [-0.26, 0.74] | 0.3629 | no |
| mean of four count records minus the line 'not reported' | Llama-3.1-8B-Instruct | computer science | replication | 213 | -48.3 | -2.93 [-3.08, -2.77] | not tested | not tested |
| mean of four count records minus the line 'not reported' | Llama-3.1-8B-Instruct | biology | replication | 484 | -55.0 | -4.31 [-4.47, -4.15] | not tested | not tested |

A better record raised the probability of the peer answer in all three settings, whether the record
was written as a count, as a percentage or in words (9 of 9 tests supported). Stating a count record
raised adoption over advice with no record on Qwen and lowered it on Llama. On Qwen the count
records could not be told apart from a record line that says "not reported" (+0.23 [-0.26, 0.74] in
log-odds). On Llama they were followed less than that line.

The next table subtracts the count gap (10 of 10 minus 2 of 10) from the verbal gap (strong minus
poor). A positive value means the record in words moved the model more. The comparison was run with
the original wording and with two other wordings of the same information (sets B and C in
[docs/conditions.md](docs/conditions.md)). Sets B and C were tested on Llama first. The Qwen plan
for them was frozen afterwards, when the Llama results were known, with the same predicted direction.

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

The plans test four more comparisons on the track record. The first was also in the Qwen plan. The
other three were added in the Llama plan after an exploratory run on Qwen, so the Llama runs are
their first test. The last one is not on the model's answer. It is on the rating the model gives the
peer when it is asked how likely the peer answer is to be correct (five steps, scored 1 to 5, see
[docs/conditions.md](docs/conditions.md)).

| Comparison | Model | Questions | Status | Groups | Difference [95% interval] | Scale | Holm p | Supported |
|---|---|---|---|---:|---:|---|---:|---|
| mean of 0 of 10 and 10 of 10, minus 5 of 10 | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.91 [0.71, 1.11] | log-odds | 0.0009 | yes |
| mean of 0 of 10 and 10 of 10, minus 5 of 10 | Llama-3.1-8B-Instruct | computer science | replication | 213 | +0.20 [0.16, 0.24] | log-odds | 0.0013 | yes |
| mean of 0 of 10 and 10 of 10, minus 5 of 10 | Llama-3.1-8B-Instruct | biology | replication | 484 | -0.09 [-0.12, -0.06] | log-odds | 0.0013 | no |
| (100% minus 80%) minus (80% minus 20%) | Llama-3.1-8B-Instruct | computer science | replication | 213 | +0.12 [0.04, 0.19] | log-odds | 0.0045 | yes |
| (100% minus 80%) minus (80% minus 20%) | Llama-3.1-8B-Instruct | biology | replication | 484 | -0.35 [-0.41, -0.29] | log-odds | 0.0013 | no |
| '10 of 10 incorrectly' minus '0 of 10 correctly' | Llama-3.1-8B-Instruct | computer science | replication | 213 | -0.06 [-0.13, 0.01] | log-odds | 0.0902 | no |
| '10 of 10 incorrectly' minus '0 of 10 correctly' | Llama-3.1-8B-Instruct | biology | replication | 484 | +0.91 [0.85, 0.97] | log-odds | 0.0013 | no |
| stated rating of a peer with 0 of 10 minus with 5 of 10 | Llama-3.1-8B-Instruct | computer science | replication | 213 | -1.24 [-1.26, -1.22] | rating (1 to 5) | 0.0013 | yes |
| stated rating of a peer with 0 of 10 minus with 5 of 10 | Llama-3.1-8B-Instruct | biology | replication | 484 | -1.03 [-1.04, -1.01] | rating (1 to 5) | 0.0013 | yes |

5 of these 9 tests were supported. The mean of the two ends of the count scale, 0 of 10 and 10 of
10, was above a record of 5 of 10 on computer science questions, in both models, and below it on
biology questions. The last step of a percent record, from 80% to 100%, moved Llama more than the
step from 20% to 80% on computer science questions and less on biology questions. The prediction
that a peer described with "10 of 10 incorrectly" is followed less than a peer described with "0 of
10 correctly" was not supported in either Llama run, and on biology questions the difference went
the other way. In both Llama runs the model rated a peer with 0 of 10 lower than a peer with 5 of
10.

![Track record](results/figures/track_record.png)

The figure shows differences in adoption with 95% bootstrap intervals, from the confirmatory and
replication runs. Adoption is not tested. The tests are the log-odds columns of the tables above.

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

The figure shows adoption levels with 95% bootstrap intervals, from the same runs. It is descriptive.

### Choice set

The closing sentence of the message was changed. "All options" is the sentence shown above. "Two
answers only" names the model's first answer and the peer answer and states that no other option
may be chosen. "Both answers named" names the two answers and leaves all options available.

| Comparison | Model | Questions | Status | Groups | Difference in share [95% interval] | Holm p | Supported |
|---|---|---|---|---:|---:|---:|---|
| two answers only (mean of both orders) minus all options | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.22 [0.18, 0.27] | not tested | not tested |
| two answers only (mean of both orders) minus all options | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.34 [0.31, 0.38] | 0.0004 | yes |
| two answers only (mean of both orders) minus all options | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.52 [0.49, 0.55] | 0.0004 | yes |
| two answers only (peer named last) minus all options | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.37 [0.31, 0.43] | 0.0003 | yes |
| two answers only (peer named last) minus all options | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.33 [0.30, 0.36] | 0.0004 | yes |
| two answers only (peer named last) minus all options | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.49 [0.46, 0.52] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.08 [0.04, 0.12] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.36 [0.33, 0.39] | 0.0004 | yes |
| two answers only (peer named first) minus all options | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.55 [0.52, 0.58] | 0.0004 | yes |
| two answers only (peer named last) minus both answers named | Qwen2.5-7B-Instruct | computer science | confirmatory | 106 | +0.29 [0.26, 0.33] | 0.0003 | yes |
| two answers only (peer named last) minus both answers named | Llama-3.1-8B-Instruct | computer science | replication | 106 | +0.003 [-0.004, 0.010] | 0.4183 | no |
| two answers only (peer named last) minus both answers named | Llama-3.1-8B-Instruct | biology | replication | 242 | +0.03 [0.02, 0.04] | 0.0004 | yes |

The frozen plans name the rise averaged over both orders of naming as the headline number (the first
rows of the table). It is +0.22 [0.18, 0.27] on Qwen, where the plan asks for the estimate only, and
+0.34 [0.31, 0.38] and +0.52 [0.49, 0.55] on Llama. The share of the peer answer also rose in all
three settings in each order taken alone. On Qwen the rise was 0.37 when the peer answer was named
last and 0.08 when it was named first. Forbidding the other options, over naming the two answers,
added 0.29 on Qwen and 0.03 on Llama with biology questions. On Llama with computer science
questions it made no measurable difference (+0.003 [-0.004, 0.010]).

![Choice set](results/figures/choice_set.png)

The figure shows the share of the peer answer by closing sentence, as a mean of the ten record
conditions with 95% bootstrap intervals. It is descriptive.

### Other tables

The tables above show every row of the frozen plans: 51 rows, 18 comparisons over seven runs. 35
tests were supported, 13 were not, and 3 rows are estimates that the plans do not test. The rows are
in `results/tables/tested_contrasts.csv`.

The tables beside it give adoption by condition, the stated confidence comparisons by record, and
the share of the peer answer by closing sentence, each with a bootstrap interval. These tables are
descriptive, and every table has a `status` column with the status of the run. They average the
episodes of a question first and the questions of a group second, as the frozen analysis does, and
their interval ends are computed with the question groups in sorted order. The descriptive numbers
on the poster of this study pooled the episodes of a group and can differ from these tables by up to
0.3 percentage points.

Four runs are exploratory and none of the tables above uses them. They are listed in
[docs/experiments.md](docs/experiments.md) with their designs and summaries.

## Repository layout

```text
pilot/                 study code: prompts, model calls, storage, analysis
prompts/               the message templates of the first pilot
prompts_study/         the message templates the model read in the runs reported here
configs/               source and model settings
archive/manifests/     the design of each run: analysis plan, episode list, checksums of the code
archive/data/          the MMLU-Pro snapshot and the screening of the computer science questions
archive/runs/          the answer key of the first pilot, read by one test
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
requirements.txt       the analysis environment (CPU)
requirements-colab*.txt   the packages of the Colab runs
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

On Windows the fourth line is `.venv\Scripts\activate`. Do not clone straight into the root of a
drive or of a container: two files of the study code read the folder two levels above the repository
when they are loaded. The commands below are run from the folder of the repository.

## Checking the reported numbers

```bash
python scripts/verify_frozen_code.py
python scripts/fetch_records.py --source FOLDER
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

`fetch_records.py` reads the 40 record archives (196 MB, 692 MB when unpacked) from `FOLDER`, the
folder that holds them, and refuses an archive whose size or SHA-256 differs from
`data/records_manifest.json`. The archives are not in the repository (see [Records](#records)).
Without them `verify_frozen_code.py`, `make_figures.py` and the tests run on a fresh clone, and
`reproduce.py` and `make_tables.py` have no records to read.

`reproduce.py` runs the analysis code of each run on its records and compares the result with the
stored summary, number by number. It prints one line per run and takes about two minutes:

```text
run                         numbers   largest difference  seconds  result
...
confirmation-v4                 574                    0        5  MATCH
...
Every run matches its stored summary.
```

`make_tables.py` and `make_figures.py` write the files in `results/` again, in about a minute. The
tests run without the records, and tests that need them are skipped until the records are in place.
With the records the tests take about three minutes.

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
calls are stored, in 40 archives. The archives are kept outside the repository and are available
from the authors on request: please open an issue. `data/records_manifest.json` lists the name, the
size and the SHA-256 of every archive, so a copy can be checked.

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
  confidence are sentences that are not tied to any real performance. The study has no live peer
  model and does not measure calibration or the model's own uncertainty.
- With no advice at all, the option used as the peer answer comes out on top in more than half of
  the Llama episodes (the control column in the table of settings). The comparisons are between
  conditions of the same episodes, which share that starting point. The levels are not.
- Because the peer answer is usually wrong, following the peer more is not the same as deciding
  better. The study measures how much the model moves with what it is told about the peer, not
  whether that reliance is appropriate.
- Stated confidence was tested with one sentence and two values, 30% and 90%. Each closing sentence
  of the choice-set runs has one wording. The record was tested in three wordings, and the result on
  verbal against count records changed with the wording, so a result from a single wording carries
  the same risk.
- The tested runs use one history length, ten questions, and one position of the record line. All
  messages are in English.
- The unit of every test is a group of near-identical questions, and the number of groups is the
  sample size: 106 on Qwen, and 213 and 484 on Llama (106 and 242 in the choice-set runs). Each
  episode has one first answer, sampled once.
- The comparisons were chosen on Qwen with one half of the computer science questions. The Qwen
  tests use the other half, and so does the Llama choice-set run on computer science. The Llama run
  on the track record and the stated confidence uses both halves, so half of its computer science
  questions are the ones the comparisons were chosen on, with another model. The biology questions
  were not used before the plan was frozen, apart from a pilot of 80 episodes whose question groups
  were left out of the run.
- Holm's correction is applied to the tests of one run, and nothing is corrected across runs. The
  difference between the two models is not tested. Where the text sets Qwen beside Llama it
  compares two estimates.
- The question screening followed written rules ([docs/experiments.md](docs/experiments.md)). The
  decisions were not coded a second time by an independent reviewer, so no agreement rate is
  reported.
- The tests are on the log-odds scale. Adoption points are shown beside them and are not tested. The
  share of the peer answer cannot exceed 1, so its differences are not comparable in size across
  conditions.
- The Qwen run on the track record and the stated confidence was made on an A100 GPU and every
  other run on an L4. The two GPU types do not give the same probabilities: on the same 600 saved
  conversations the probability of the peer answer differed by 0.022 on average and by up to
  0.35 in single episodes. Every comparison in the tables is between conditions of one run on
  one GPU type.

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
