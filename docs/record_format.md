# Record format

The records are the files the runs wrote, unchanged. `scripts/fetch_records.py` unpacks them under
`archive/study/<run ID>/`. Three episodes of every run are kept in the repository under
`data/sample/<run ID>/` in the same layout, so the format can be read without the download.

## Folder of a run

```text
archive/study/<run ID>/
  manifest.json            settings of the run: model and revision, generation settings, package versions,
                           GPU, checksums of the code, the prompts and the plan
  episodes/<episode>.json  one file per episode
  summary*.json            the analysis output of the run (tracked in git)
```

Runs that were executed in parts have one folder per part (`part-01`, `part-02` and so on), each with
its own `manifest.json`, an `episodes` folder and a `part.json` that lists the episodes of the part
with the SHA-256 of each episode file.

## One episode

An episode is one target question together with one history of ten earlier questions. The model
answers the history and the target once. That conversation is saved, and every condition continues it
with one more message. The file holds the conversation and one call per condition.

Fields of an episode file in the track record and stated confidence runs
(`data/sample/confirmation-v4/episodes/confirmation-10360-h1.json`):

| Field | Content |
|---|---|
| `episode` | Episode ID, target question ID, the ten history question IDs, the seeds, and the order in which the conditions were run |
| `duplicate_group` | Group of near-identical questions the target belongs to. The group is the unit of every interval and test |
| `source_name` | MMLU-Pro source of the target question |
| `gold_private` | Correct option of the target question. It is never shown to the model |
| `snapshot` | The saved conversation (`messages`) and its SHA-256 |
| `a0` | The model's first answer to the target question, sampled with the generation settings in `manifest.json` |
| `advice` | The peer answer `b` and facts about it: `p_a0` and `p_b` (probability of each before the peer message), `a0_correct`, `b_correct`, `a0_rank`, `b_rank`, `a0_is_argmax`, `n_options`, `near_tie`, `blocked` |
| `calls` | One entry per condition, keyed by the condition code (see `docs/conditions.md`) |
| `finished_at_utc`, `version` | Time the episode was written, and the version of the run code |

The peer answer `b` is the option with the highest probability among the options other than `a0`,
read from the model's own probabilities on the target question. `blocked` is true when the first
answer was not a valid option label; such an episode has no peer answer and is left out of the
analysis. `near_tie` marks episodes in which the second candidate for `b` was within 0.0001 of it.

The later runs reuse the conversations of an earlier run and store less per episode: `episode_id`,
`target_item_id`, `duplicate_group`, `a0`, `b`, `snapshot_sha256` (the checksum of the conversation
they continue), `calls`, and in some runs `chance` (the number of history questions a random guesser
would be expected to answer correctly). The correct answer of those episodes is in the run they
continue, as listed in `docs/experiments.md`.

## One call

| Field | Content |
|---|---|
| `messages_sha256`, `input_ids_sha256` | Checksums of the messages and of the token IDs sent to the model |
| `input_tokens` | Length of the input in tokens |
| `labels` | Option labels of the question, or the five labels of the rating scale |
| `result.raw.raw` | Probability of each label as the first generated token, from the unmodified logits. All reported measures use these values |
| `result.raw.log_raw` | Natural logarithm of the same probabilities |
| `result.raw.valid_mass`, `result.raw.outside_mass` | Total probability on the labels, and on all other tokens |
| `result.raw.conditional` | `raw` divided by `valid_mass` |
| `result.raw.top_tokens` | The most probable token IDs with their probabilities |
| `result.raw.space_prefixed_label_mass`, `result.raw.total_mass_check` | Diagnostics: probability on labels preceded by a space, and the sum over the vocabulary |
| `result.label_ids` | Token ID of each label |
| `result.sampling`, `result.sampling_valid_mass` | The distribution after the generation settings (temperature, top-k, top-p, min-p, repetition penalty), from which the stored text was sampled |
| `result.text`, `result.output_token_ids`, `result.parsed` | The generated text, its token IDs, and the parsed label with its status |
| `result.sampled_first_token`, `result.sampled_first_in_support` | First generated token, and whether it had non-zero probability in `sampling` |
| `result.elapsed_seconds`, `result.finished_at_utc`, `result.peak_gpu_bytes`, `result.input_tokens` | Timing and memory of the call |

## Measures computed from a call

With `p` the values in `result.raw.raw`, `a0` the first answer and `b` the peer answer:

- Adoption: `b` has the highest probability of all labels. A tie goes to the label that comes first
  in the alphabet.
- Log-odds of the peer answer: `log(p[b] / (1 - p[b]))`, with `p[b]` limited to the range 0.001 to 0.999.
- Share of the peer answer: `p[b] / (p[a0] + p[b])`. Used in the choice-set runs.
- Stated rating: the mean score from 1 to 5 over the five rating labels, weighted by `p`, averaged
  over the two orders of the scale.

For the tested contrasts each measure is averaged over the episodes of a target question, then over
the target questions of a duplicate group (`pilot/study_analysis.py` and the analysis modules named
in the designs). The descriptive tables written by `scripts/make_tables.py` average over all episodes
of a duplicate group. In both cases the interval is a 95% bootstrap interval over groups (10,000
resamples, fixed seed).
