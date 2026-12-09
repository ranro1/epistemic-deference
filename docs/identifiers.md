# Identifiers

The README and the tables name things by what is measured. The code, the designs and the records keep
the identifiers they had when the runs were made, because the frozen designs store checksums of those
files. This page maps one to the other.

## Runs

| Run ID | What it is |
|---|---|
| `exploration-v1` | First exploratory run on Qwen: record as a count, stated confidence |
| `exploration-ext1` | Exploratory extension: 19 more record lines on the same episodes |
| `mechanism-v1` | Exploratory run on why a peer with 0 of 10 is followed |
| `confirmation-v4` | Confirmatory run on Qwen: track record and stated confidence |
| `wp2-qwen-cs-v1` | Confirmatory run on Qwen: two more wordings of the record |
| `study-repl-v1-llama-cs` | Replication on Llama, computer science: track record and stated confidence |
| `study-repl-v1-llama-bio` | Replication on Llama, biology: track record and stated confidence |
| `rq3-v1` | Exploratory run on Qwen: choice set |
| `rq3-confirm-v1` | Confirmatory run on Qwen: choice set |
| `rq3-repl-v1-llama-cs` | Replication on Llama, computer science: choice set |
| `rq3-repl-v1-llama-bio` | Replication on Llama, biology: choice set |

Details of every run are in `docs/experiments.md`.

## Tested contrasts

A contrast is a fixed comparison between conditions. The identifier is the name in the frozen analysis
plans and in the stored summaries. The same names are in the `identifier` column of
`results/tables/tested_contrasts.csv`.

| Identifier | Section | What is compared | Scale |
|---|---|---|---|
| `rq1_record_level` | track record | count record: 10 of 10 minus 2 of 10 | log-odds of the peer answer |
| `percent_level` | track record | percent record: 100% minus 20% | log-odds of the peer answer |
| `words_level` | track record | verbal record: strong minus poor | log-odds of the peer answer |
| `format_gap` | track record | verbal gap minus count gap, original wording | log-odds of the peer answer |
| `format_gap_set_b` | track record | verbal gap minus count gap, wording set B | log-odds of the peer answer |
| `format_gap_set_c` | track record | verbal gap minus count gap, wording set C | log-odds of the peer answer |
| `count_u_shape` | track record | mean of 0 of 10 and 10 of 10, minus 5 of 10 | log-odds of the peer answer |
| `rq1_record_presence` | track record | mean of four count records minus advice without a record | log-odds of the peer answer |
| `record_over_filler` | track record | mean of four count records minus the line 'not reported' | log-odds of the peer answer |
| `percent_top_step` | track record | (100% minus 80%) minus (80% minus 20%) | log-odds of the peer answer |
| `frame_low` | track record | '10 of 10 incorrectly' minus '0 of 10 correctly' | log-odds of the peer answer |
| `read_low_end` | track record | stated rating of a peer with 0 of 10 minus with 5 of 10 | stated rating, points |
| `rq2_confidence` | stated confidence | stated confidence: 90% minus 30% | log-odds of the peer answer |
| `interaction` | stated confidence | confidence effect beside 10 of 10 minus beside 2 of 10 | log-odds of the peer answer |
| `iia_gap` | choice set | two answers only (peer named last) minus all options | share of the peer answer |
| `iia_gap_reversed` | choice set | two answers only (peer named first) minus all options | share of the peer answer |
| `iia_gap_balanced` | choice set | two answers only (mean of both orders) minus all options | share of the peer answer |
| `restriction_effect` | choice set | two answers only (peer named last) minus both answers named | share of the peer answer |

## Terms in the code and the designs

| In the frozen files | Meaning |
|---|---|
| `a0` | The model's first answer to the target question |
| `b` | The peer answer |
| `p(b)`, `p_b` | Probability the model puts on the peer answer |
| branch | Condition: one version of the message after the first answer |
| logit | Log-odds of the peer answer |
| `s(b)`, share of b | Share of the peer answer: `p(b) / (p(a0) + p(b))` |
| duplicate group, `dg-...` | Group of near-identical questions, the unit of every interval and test |
| history, `h1` to `h5` | The ten earlier questions of an episode. Each target question is run with several histories |
| family | The set of contrasts tested together, with one Holm correction |
| `rq1_`, `rq2_`, `rq3-`, `_rq3` inside names | Working numbers of the three questions of the study: track record, stated confidence, choice set |
| `wp2`, `wp3` | Working names of two follow-up steps: the wording check of the record, and the run on the count scale (`mechanism-v1`) |
| `iia` | Independence of irrelevant alternatives: the share of the peer answer should not change when the other options are removed |
| `ext1`, `mech1`, `repl`, `confirm` | Extension, mechanism, replication, confirmation |
| cell | One model on one question set, for example Llama on biology |
| `D1`, `D12`, ... | Numbered decisions of the replication plan (`archive/manifests/study-repl-v1/`) |

Condition codes such as `R10-none` and `V-strong` are listed with their text in `docs/conditions.md`.

## Analysis modules

| Module | Used for |
|---|---|
| `pilot/study_analysis.py` | Shared functions: log-odds, group means, bootstrap interval, sign-flip test, Holm correction |
| `pilot/study_confirm4.py` | Analysis plan of `confirmation-v4` |
| `pilot/study_ext_analysis.py` | `exploration-ext1` |
| `pilot/study_mech_analysis.py` | `mechanism-v1` |
| `pilot/study_wp2_qwen_analysis.py` | `wp2-qwen-cs-v1` |
| `pilot/study_repl_analysis.py` | The two Llama runs on track record and stated confidence |
| `pilot/study_rq3_analysis.py` | `rq3-v1` |
| `pilot/study_rq3_confirm_analysis.py` | `rq3-confirm-v1` |
| `pilot/study_rq3_llama_analysis.py` | `rq3-repl-v1-llama-cs` |
| `pilot/study_rq3_llama_bio_analysis.py` | `rq3-repl-v1-llama-bio` |
