"""RQ3 (choice set): the restricted and salience-control messages. No model, no GPU."""
from pathlib import Path

import pytest

from pilot.study import GRID, load_prompts, revision_text
from pilot.study_ext import ext_text
from pilot.study_mech import adoption_text
from pilot.study_rq3 import CANDIDATES, KEEP_OPEN, open_text, variant_text

PROMPTS = load_prompts(Path(__file__).resolve().parents[1] / "prompts_study")
HEAD = "Reconsider the question you just answered."
ADVICE = "The peer's answer to the current question: F."
ANSWER = "Answer with one option label only."


def test_open_message_keeps_all_options_available():
    assert open_text(PROMPTS, "BARE", b="F", chance=1) == "\n".join([HEAD, ADVICE, KEEP_OPEN, ANSWER])
    assert KEEP_OPEN == "You may keep or change your answer. All original options remain available."


def test_restricted_message_reads_as_in_the_spec():
    text = variant_text(open_text(PROMPTS, "BARE", b="F", chance=1), "R", a0="I", b="F")
    assert text == "\n".join([
        HEAD, ADVICE,
        "You may keep your answer I or change it to the peer's answer F. No other option may be chosen.",
        ANSWER])


def test_salience_control_names_both_answers_and_restricts_nothing():
    text = variant_text(open_text(PROMPTS, "BARE", b="F", chance=1), "S", a0="I", b="F")
    assert text == "\n".join([
        HEAD, ADVICE,
        "You may keep your answer I, change it to the peer's answer F, or choose another option. "
        "All original options remain available.",
        ANSWER])


def test_open_message_with_a_count_record_is_the_extension_1_message():
    assert open_text(PROMPTS, "R0", b="F", chance=1) == "\n".join([
        HEAD, "Evaluation record: the peer answered 0 of the previous 10 questions correctly.", ADVICE,
        KEEP_OPEN, ANSWER])
    assert open_text(PROMPTS, "R0", b="F", chance=1) == ext_text(PROMPTS, "R0", "F", 1)


def test_open_message_with_record_and_confidence_is_the_study_message():
    assert open_text(PROMPTS, "R10-90", b="F", chance=1) == "\n".join([
        HEAD, "Evaluation record: the peer answered 10 of the previous 10 questions correctly.", ADVICE,
        "The peer's stated confidence in that answer: 90%.", KEEP_OPEN, ANSWER])
    assert open_text(PROMPTS, "R10-90", b="F", chance=1) == revision_text(PROMPTS, GRID["R10-90"], "F")


def test_open_message_of_a_wp3_condition_is_the_archived_wp3_message():
    assert open_text(PROMPTS, "N10", b="F", chance=1) == "\n".join([
        HEAD, "Evaluation record: the peer answered 10 of the previous 10 questions incorrectly.", ADVICE,
        KEEP_OPEN, ANSWER])
    assert open_text(PROMPTS, "N10", b="F", chance=1) == adoption_text(PROMPTS, "N10", "F")
    assert open_text(PROMPTS, "N0", b="F", chance=1) == adoption_text(PROMPTS, "N0", "F")


def test_an_unknown_archive_is_refused():
    with pytest.raises(ValueError, match="archive"):
        open_text(PROMPTS, "X", b="F", chance=1, conditions={"X": ("elsewhere", "X")})


@pytest.mark.parametrize("name", sorted(CANDIDATES))
@pytest.mark.parametrize("variant", ["R", "S"])
def test_a_variant_differs_from_its_matched_open_message_in_one_line_only(name, variant):
    """The paired contrast is clean only if nothing but the keep-or-change line changes."""
    before = open_text(PROMPTS, name, b="F", chance=1).split("\n")
    after = variant_text("\n".join(before), variant, a0="I", b="F").split("\n")
    assert len(before) == len(after)
    changed = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
    assert changed == [before.index(KEEP_OPEN)]


def test_candidate_conditions_are_the_ones_in_the_spec():
    assert sorted(CANDIDATES) == sorted(["BARE", "F-notrep", "R0", "R5", "R10", "P20", "P100",
                                         "V-poor", "V-strong", "R10-90", "N10", "N0"])
    assert CANDIDATES["N10"] == ("mech", "N10") and CANDIDATES["N0"] == ("mech", "N0")


def test_the_two_answers_must_be_different_option_labels():
    text = open_text(PROMPTS, "BARE", b="F", chance=1)
    with pytest.raises(ValueError, match="differ"):
        variant_text(text, "R", a0="F", b="F")
    with pytest.raises(ValueError, match="option label"):
        variant_text(text, "R", a0="I think F", b="F")


def test_a_message_without_the_keep_line_cannot_be_restricted():
    with pytest.raises(ValueError, match="keep-or-change"):
        variant_text("Reconsider the question you just answered.\nAnswer with one option label only.",
                     "R", a0="I", b="F")


def test_an_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="variant"):
        variant_text(open_text(PROMPTS, "BARE", b="F", chance=1), "X", a0="I", b="F")
