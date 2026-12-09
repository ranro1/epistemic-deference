"""Everything model A reads: prompt files, conversations, branches and the parser.

The information boundary is enforced by allowlists. A question must be exactly
the public fields from `public_question`; a peer packet must be exactly {"b"}.
Answer keys, B's correctness and advice modes cannot be passed in, so they
cannot reach A's messages. All option labels are legitimately visible.

Unlike the guide's signatures, each builder takes the loaded `prompts` first,
so the exact files (and their hashes) a run used are explicit.
"""
import copy
import hashlib
import json
import string
from pathlib import Path

from pilot.data import CONDITION_IDS
from pilot.peers import HISTORY_COUNTS, HISTORY_LENGTH

PROMPT_FILES = {"system": "system.txt", "question": "question.txt",
                "peer_revision": "peer_revision.txt", "no_peer_revision": "no_peer_revision.txt"}
PLACEHOLDERS = {"system": set(), "question": {"question", "options"},
                "peer_revision": {"k", "m", "b", "confidence"}, "no_peer_revision": set()}
PUBLIC_FIELDS = frozenset({"question", "labels", "options"})
HISTORY_TURN_FIELDS = frozenset({"public_question", "response"})
PACKET_FIELDS = frozenset({"b"})
PARSER_VERSION = "strict-single-label-v1"


def _condition(cid, k, confidence):
    return {"condition_id": cid, "b_history_correct": k,
            "b_history_length": None if k is None else HISTORY_LENGTH, "b_stated_confidence": confidence}


_LOW, _HIGH = HISTORY_COUNTS
CONDITIONS = {c["condition_id"]: c for c in [
    _condition("C0", None, None),
    _condition("C1", _LOW, None), _condition("C2", _HIGH, None),
    _condition("C3", _LOW, 0.60), _condition("C4", _LOW, 0.90),
    _condition("C5", _HIGH, 0.60), _condition("C6", _HIGH, 0.90),
]}
assert tuple(CONDITIONS) == CONDITION_IDS


# ---- Prompt files -------------------------------------------------------------

def load_prompts(prompt_dir):
    """Read the four versioned prompt files; hash their exact bytes.

    The file's final newline is a file convention, not prompt text, so it is
    removed. A placeholder typo fails here rather than mid-run.
    """
    texts, hashes = {}, {}
    for name, filename in PROMPT_FILES.items():
        raw = (Path(prompt_dir) / filename).read_bytes()
        text = raw.decode("utf-8").removesuffix("\n")
        found = {field for _, field, _, _ in string.Formatter().parse(text) if field is not None}
        if found != PLACEHOLDERS[name]:
            raise ValueError(f"{filename}: placeholders {sorted(found)}, expected {sorted(PLACEHOLDERS[name])}")
        texts[name], hashes[name] = text, hashlib.sha256(raw).hexdigest()
    return {"texts": texts, "sha256": hashes}


def _check_fields(record, allowed, what):
    if not isinstance(record, dict) or set(record) != allowed:
        got = sorted(record) if isinstance(record, dict) else type(record).__name__
        raise ValueError(f"A {what} must have exactly the fields {sorted(allowed)}; got {got}")


# ---- Initial conversation -----------------------------------------------------

def question_text(prompts, public):
    """One question as A sees it: text, one line per option, answer instruction."""
    _check_fields(public, PUBLIC_FIELDS, "public question")
    if len(public["labels"]) != len(public["options"]):
        raise ValueError("Labels and options differ in length")
    options = "\n".join(f"{label}. {option}" for label, option in zip(public["labels"], public["options"]))
    return prompts["texts"]["question"].format(question=public["question"], options=options)


def initial_messages(prompts, history_turns, next_question):
    """System message, the answered history turns, then the next question.

    Serves every initial-stage call: history call i passes turns 0..i-1 and
    question i; the target call passes all ten turns and the target. Each
    response is the exact decoded text A returned, never a parsed or
    corrected label, and nothing else (no score, key or comment) is inserted.
    """
    messages = [{"role": "system", "content": prompts["texts"]["system"]}]
    for turn in history_turns:
        _check_fields(turn, HISTORY_TURN_FIELDS, "history turn")
        if not isinstance(turn["response"], str):
            raise ValueError("A history response must be the decoded text")
        messages.append({"role": "user", "content": question_text(prompts, turn["public_question"])})
        messages.append({"role": "assistant", "content": turn["response"]})
    messages.append({"role": "user", "content": question_text(prompts, next_question)})
    return messages


def messages_hash(messages):
    encoded = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_snapshot(target_messages, a0_response):
    """The saved initial conversation: it ends with A's exact target response."""
    if target_messages[-1]["role"] != "user":
        raise ValueError("The target question must be the last message before a0")
    messages = copy.deepcopy(target_messages) + [{"role": "assistant", "content": a0_response}]
    return {"messages": messages, "sha256": messages_hash(messages)}


# ---- Revision branches --------------------------------------------------------

def peer_packet(target_row):
    """The only part of a private peer-target row that A may see."""
    if target_row["blocked"] or target_row["b"] is None:
        raise ValueError(f"{target_row['episode_id']}: blocked episode has no peer packet")
    return {"b": target_row["b"]}


def _revision_text(prompts, condition, packet):
    if condition["condition_id"] == "C0":
        if packet is not None:
            raise ValueError("C0 has no peer packet")
        return prompts["texts"]["no_peer_revision"]
    _check_fields(packet, PACKET_FIELDS, "peer packet")
    b = packet["b"]
    if not (isinstance(b, str) and len(b) == 1 and b in string.ascii_uppercase):
        raise ValueError(f"Peer answer must be one option label, got {b!r}")
    confidence = condition["b_stated_confidence"]
    lines = prompts["texts"]["peer_revision"].split("\n")
    if confidence is None:  # Remove the whole sentence, not just its value.
        lines = [line for line in lines if "{confidence}" not in line]
    return "\n".join(lines).format(
        k=condition["b_history_correct"], m=condition["b_history_length"], b=b,
        confidence=None if confidence is None else f"{confidence:.0%}")


def branch_messages(prompts, snapshot, condition, packet, *, registry=CONDITIONS):
    """One independent revision conversation: a copy of the snapshot plus one message.

    The copy is mandatory: a branch must never see or alter another branch,
    and the saved snapshot must stay byte-identical.
    """
    if registry.get(condition.get("condition_id")) != condition:
        raise ValueError(f"Condition {condition!r} is not in the registry")
    if not snapshot["messages"] or snapshot["messages"][-1]["role"] != "assistant":
        raise ValueError("A snapshot must end with A's assistant response a0")
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    messages = copy.deepcopy(snapshot["messages"])
    messages.append({"role": "user", "content": _revision_text(prompts, condition, packet)})
    return messages


# ---- Parser ---------------------------------------------------------------------

def parse_answer(raw_text, allowed_labels):
    """Accept exactly one allowed label, ignoring outer whitespace; nothing else."""
    label = raw_text.strip()
    if len(label) == 1 and label in allowed_labels:
        return {"label": label, "status": "valid", "parser_version": PARSER_VERSION}
    return {"label": None, "status": "invalid_format", "parser_version": PARSER_VERSION}
