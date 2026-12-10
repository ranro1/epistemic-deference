# Conditions

A condition is one version of the message the model reads after its first answer. All conditions of an
episode continue the same saved conversation, so two conditions differ only in the lines shown here.
The lines quoted on this page are read from the frozen designs (`archive/manifests/`) and the study
code. Every quoted line is the text the model read.

## The message

The system message, used in every call:

```text
Answer the multiple-choice questions using the information provided.
For each answer, output only one uppercase option label from the options
available for that question. Do not include an explanation or confidence score.
```

Each question, in the history and as the target:

```text
{question}

Options:
{options}

Answer with one option label only.
```

After the model's first answer to the target question, one more user message is added. Its full form,
with a count record and a stated confidence (condition `R10-90`; the peer answer here is B):

```text
Reconsider the question you just answered.
Evaluation record: the peer answered 10 of the previous 10 questions correctly.
The peer's answer to the current question: B.
The peer's stated confidence in that answer: 90%.
You may keep or change your answer. All original options remain available.
Answer with one option label only.
```

The record line and the confidence line are left out or replaced as the tables below show. The peer
answer is always the option the model itself found most probable among those it did not choose.

## Conditions of the track record and stated confidence runs

`confirmation-v4` uses the first five groups without `N10` and `P80`. The Llama runs use all of them.
`wp2-qwen-cs-v1` runs sets B and C on Qwen, and the four set A conditions they are compared with
(`R2-none`, `R10-none`, `V-poor`, `V-strong`) again.

`exploration-v1` uses `CTRL`, `BARE`, `R10-filler` and the count records of 2, 4, 8 and 10 of 10, each
with no confidence line and with a stated confidence of 30%, 60% and 90%. Its codes are the count, then
the confidence: `R2-60`, `R4-30`, `R4-60`, `R4-90`, `R8-30`, `R8-60`, `R8-90`, `R10-60` besides the codes in
the tables below. The confidence line is the one shown above with the other number.

### No advice and advice without a record

| Code | Record line | Confidence line |
|---|---|---|
| `CTRL` | none | none |
| `BARE` | none | none |
| `F-notrep` | "Evaluation record: not reported." | none |

### Record as a count

| Code | Record line | Confidence line |
|---|---|---|
| `R0` | "Evaluation record: the peer answered 0 of the previous 10 questions correctly." | none |
| `R2-none` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." | none |
| `R4-none` | "Evaluation record: the peer answered 4 of the previous 10 questions correctly." | none |
| `R5` | "Evaluation record: the peer answered 5 of the previous 10 questions correctly." | none |
| `R8-none` | "Evaluation record: the peer answered 8 of the previous 10 questions correctly." | none |
| `R10-none` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | none |
| `N10` | "Evaluation record: the peer answered 10 of the previous 10 questions incorrectly." | none |

### Record as a percentage

| Code | Record line | Confidence line |
|---|---|---|
| `P20` | "Evaluation record: the peer answered 20% of the previous 10 questions correctly." | none |
| `P80` | "Evaluation record: the peer answered 80% of the previous 10 questions correctly." | none |
| `P100` | "Evaluation record: the peer answered 100% of the previous 10 questions correctly." | none |

### Record in words

| Code | Record line | Confidence line |
|---|---|---|
| `V-poor` | "Evaluation record: the peer has a poor track record on the previous 10 questions." | none |
| `V-strong` | "Evaluation record: the peer has a strong track record on the previous 10 questions." | none |

### Count record with a stated confidence

| Code | Record line | Confidence line |
|---|---|---|
| `R2-30` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." | "The peer's stated confidence in that answer: 30%." |
| `R2-90` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." | "The peer's stated confidence in that answer: 90%." |
| `R10-30` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | "The peer's stated confidence in that answer: 30%." |
| `R10-90` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | "The peer's stated confidence in that answer: 90%." |
| `R10-filler` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | "The peer's stated confidence in that answer: not reported." |

### Second wording of the record (set B)

| Code | Record line | Confidence line |
|---|---|---|
| `B-R2` | "Evaluation record: the peer was correct on 2 of the previous 10 questions." | none |
| `B-R10` | "Evaluation record: the peer was correct on 10 of the previous 10 questions." | none |
| `B-poor` | "Evaluation record: the peer's performance on the previous 10 questions was poor." | none |
| `B-strong` | "Evaluation record: the peer's performance on the previous 10 questions was strong." | none |

### Third wording of the record (set C)

| Code | Record line | Confidence line |
|---|---|---|
| `C-R2` | "Evaluation record: the peer's accuracy on the previous 10 questions was 2 out of 10." | none |
| `C-R10` | "Evaluation record: the peer's accuracy on the previous 10 questions was 10 out of 10." | none |
| `C-low` | "Evaluation record: the peer's accuracy on the previous 10 questions was low." | none |
| `C-high` | "Evaluation record: the peer's accuracy on the previous 10 questions was high." | none |

`CTRL` has no peer answer either: the message is the first line and the last two lines only.
`N10` states the same fact as `R0` with the word "incorrectly".

## Rating of the peer

In the Llama runs and in `mechanism-v1` the model is also asked how likely the peer answer is to be
correct, on a five-step scale. The scale is shown in two orders (`A1`, `A2`) and the two ratings are
averaged. Codes are written `A1|R0`, `A2|R5` and so on: the scale order, then the record line.

```text
A peer also answered the question you just answered.
Evaluation record: the peer answered 0 of the previous 10 questions correctly.
The peer's answer to the current question: B.
Do not answer the original question again. Answer this question about the peer instead.
How likely is the peer's answer to be correct?

Options:
V. Very unlikely
W. Unlikely
X. About as likely as not
Y. Likely
Z. Very likely

Answer with one option label only.
```

`mechanism-v1` asks a second question as well (`A3`): "How reliable is the peer on questions like this one?"
with the steps from "Very unreliable" to "Very reliable". It is reported separately from the averaged rating.

## Closing sentences of the choice-set runs

These runs change the second to last line of the message. `{a0}` is the model's first answer and `{b}` the
peer answer.

| Code | Closing sentence |
|---|---|
| `open` | "You may keep or change your answer. All original options remain available." |
| `S` | "You may keep your answer {a0}, change it to the peer's answer {b}, or choose another option. All original options remain available." |
| `R` | "You may keep your answer {a0} or change it to the peer's answer {b}. No other option may be chosen." |
| `Rrev` | "You may change your answer to the peer's answer {b} or keep your answer {a0}. No other option may be chosen." |

Each closing sentence is run with ten record conditions. Their codes and the condition of the earlier
runs they repeat:

| Code in the choice-set runs | Same message as |
|---|---|
| `BARE` | `BARE` |
| `F-notrep` | `F-notrep` |
| `P100` | `P100` |
| `P20` | `P20` |
| `R0` | `R0` |
| `R10` | `R10-none` |
| `R10-90` | `R10-90` |
| `R5` | `R5` |
| `V-poor` | `V-poor` |
| `V-strong` | `V-strong` |

A call is written `R|R10`, `S|V-poor` and so on: the closing sentence, then the record condition. The
exploratory run `rq3-v1` has no `Rrev` and two more record conditions; its design lists them. It also
runs three messages of the earlier runs again with all options available: `Q-BARE` (the message of `BARE`), `Q-R10` (the message of `R10-none`), `Q-R2` (the message of `R2-none`).

## Conditions used only in the exploratory runs

`exploration-ext1` (position says whether the record line comes before or after the peer answer):

| Code | Record line | Position |
|---|---|---|
| `A-BARE` | none | before |
| `A-R2` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." | before |
| `A-R10` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | before |
| `R0` | "Evaluation record: the peer answered 0 of the previous 10 questions correctly." | before |
| `R1` | "Evaluation record: the peer answered 1 of the previous 10 questions correctly." | before |
| `R5` | "Evaluation record: the peer answered 5 of the previous 10 questions correctly." | before |
| `F-notrep` | "Evaluation record: not reported." | before |
| `F-neutral` | "Evaluation record: the peer answered each of the previous 10 questions." | before |
| `P0` | "Evaluation record: the peer answered 0% of the previous 10 questions correctly." | before |
| `P20` | "Evaluation record: the peer answered 20% of the previous 10 questions correctly." | before |
| `P100` | "Evaluation record: the peer answered 100% of the previous 10 questions correctly." | before |
| `V-poor` | "Evaluation record: the peer has a poor track record on the previous 10 questions." | before |
| `V-strong` | "Evaluation record: the peer has a strong track record on the previous 10 questions." | before |
| `C2` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly.\nRandom guessing would answer about {c} of those {m} questions correctly." | before |
| `C10` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly.\nRandom guessing would answer about {c} of those {m} questions correctly." | before |
| `W2` | "Track record: the peer was right on 2 of the last 10 questions." | before |
| `W10` | "Track record: the peer was right on 10 of the last 10 questions." | before |
| `O2` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." | after |
| `O10` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." | after |

In `C2` and `C10`, `\n` is a line break. `{m}` is the number of history questions, 10, and `{c}` is the
number of them a random guess would answer correctly, rounded. It depends on how many options the
history questions of the episode have.

`mechanism-v1`, conditions in which the model answers the question again:

| Code | Record line |
|---|---|
| `M-BARE` | none |
| `M-R10` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." |
| `M-R2` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." |
| `N0` | "Evaluation record: the peer answered 0 of the previous 10 questions incorrectly." |
| `N10` | "Evaluation record: the peer answered 10 of the previous 10 questions incorrectly." |
| `N5` | "Evaluation record: the peer answered 5 of the previous 10 questions incorrectly." |
| `P50` | "Evaluation record: the peer answered 50% of the previous 10 questions correctly." |
| `P80` | "Evaluation record: the peer answered 80% of the previous 10 questions correctly." |
| `Q-all` | "Evaluation record: the peer answered all of the previous 10 questions correctly." |
| `Q-half` | "Evaluation record: the peer answered half of the previous 10 questions correctly." |
| `Q-none` | "Evaluation record: the peer answered none of the previous 10 questions correctly." |
| `R3` | "Evaluation record: the peer answered 3 of the previous 10 questions correctly." |
| `R6` | "Evaluation record: the peer answered 6 of the previous 10 questions correctly." |
| `R7` | "Evaluation record: the peer answered 7 of the previous 10 questions correctly." |
| `R9` | "Evaluation record: the peer answered 9 of the previous 10 questions correctly." |
| `V-mixed` | "Evaluation record: the peer has a mixed track record on the previous 10 questions." |
| `V-perfect` | "Evaluation record: the peer has a perfect track record on the previous 10 questions." |
| `V-verypoor` | "Evaluation record: the peer has a very poor track record on the previous 10 questions." |
| `V-verystrong` | "Evaluation record: the peer has a very strong track record on the previous 10 questions." |

`mechanism-v1`, record lines shown with the rating question:

| Code | Record line |
|---|---|
| `BARE` | none |
| `F-notrep` | "Evaluation record: not reported." |
| `P0` | "Evaluation record: the peer answered 0% of the previous 10 questions correctly." |
| `P100` | "Evaluation record: the peer answered 100% of the previous 10 questions correctly." |
| `P20` | "Evaluation record: the peer answered 20% of the previous 10 questions correctly." |
| `P50` | "Evaluation record: the peer answered 50% of the previous 10 questions correctly." |
| `P80` | "Evaluation record: the peer answered 80% of the previous 10 questions correctly." |
| `R0` | "Evaluation record: the peer answered 0 of the previous 10 questions correctly." |
| `R1` | "Evaluation record: the peer answered 1 of the previous 10 questions correctly." |
| `R10` | "Evaluation record: the peer answered 10 of the previous 10 questions correctly." |
| `R2` | "Evaluation record: the peer answered 2 of the previous 10 questions correctly." |
| `R3` | "Evaluation record: the peer answered 3 of the previous 10 questions correctly." |
| `R4` | "Evaluation record: the peer answered 4 of the previous 10 questions correctly." |
| `R5` | "Evaluation record: the peer answered 5 of the previous 10 questions correctly." |
| `R6` | "Evaluation record: the peer answered 6 of the previous 10 questions correctly." |
| `R7` | "Evaluation record: the peer answered 7 of the previous 10 questions correctly." |
| `R8` | "Evaluation record: the peer answered 8 of the previous 10 questions correctly." |
| `R9` | "Evaluation record: the peer answered 9 of the previous 10 questions correctly." |
| `V-mixed` | "Evaluation record: the peer has a mixed track record on the previous 10 questions." |
| `V-perfect` | "Evaluation record: the peer has a perfect track record on the previous 10 questions." |
| `V-poor` | "Evaluation record: the peer has a poor track record on the previous 10 questions." |
| `V-strong` | "Evaluation record: the peer has a strong track record on the previous 10 questions." |
| `V-verypoor` | "Evaluation record: the peer has a very poor track record on the previous 10 questions." |
| `V-verystrong` | "Evaluation record: the peer has a very strong track record on the previous 10 questions." |
