"""The call contract without a GPU: a fake tokenizer and fake backends stand in for Qwen."""
import copy
import json
import time
from pathlib import Path

import pytest

from pilot.model import (RESULT_FIELDS, Generator, generation_kwargs, length_problem, load_settings,
                         render_input, environment_info)

ROOT = Path(__file__).resolve().parents[1]
EOS = 0
FACTS = {"context_window": 300, "eos_token_id": [EOS], "pad_token_id": EOS}
SESSION = {"session_id": "s-test", "environment_fingerprint": "f-test"}
MESSAGES = [{"role": "system", "content": "Answer with a label."},
            {"role": "user", "content": "Which?\nA. x\nB. y\nC. z\nAnswer with one option label only."}]
CALL = {"call_id": "run:ep:target", "attempt_id": "attempt-001", "allowed_labels": ["A", "B", "C"]}


class FakeTokenizer:
    """One token per character (its code point); token 0 is end-of-sequence."""
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        text = "".join(f"[{m['role']}]{m['content']}[end]\n" for m in messages)
        return text + "[assistant]"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == EOS))


def tokens(text, eos=True):
    return [ord(c) for c in text] + ([EOS] if eos else [])


def replying(text, eos=True):
    seen = []

    def backend(input_ids, kwargs):
        seen.append((list(input_ids), kwargs))
        return {"output_token_ids": tokens(text, eos), "peak_gpu_memory_bytes": 1234}
    backend.seen = seen
    return backend


def failing(err):
    def backend(input_ids, kwargs):
        raise err
    return backend


@pytest.fixture
def settings():
    return load_settings(ROOT / "configs/pilot.json")


def generator(settings, backend, facts=FACTS):
    return Generator(FakeTokenizer(), backend, settings, facts, SESSION)


# ---- Settings ---------------------------------------------------------------------

def test_settings_match_kairos_and_name_every_value(settings):
    kwargs = generation_kwargs(settings, FACTS)
    assert kwargs == {"do_sample": True, "num_beams": 1, "max_new_tokens": 16, "temperature": 0.7,
                      "top_p": 0.9, "top_k": 50, "min_p": 0.02, "repetition_penalty": 1.05, "seed": 42,
                      "max_time": 120.0, "eos_token_id": [EOS], "pad_token_id": EOS}
    assert settings["limits"]["input_cap_tokens"] == 8192


def write_settings(tmp_path, settings):
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(settings))
    return path


@pytest.mark.parametrize("change, message", [
    ({"typical_p": 0.9}, "generation settings"),  # A setting we did not choose.
    ({"do_sample": False}, "one answer per call"),
    ({"num_beams": 4}, "one answer per call"),
    ({"seed": None}, "seed"),
])
def test_other_generation_settings_are_refused(tmp_path, settings, change, message):
    bad = copy.deepcopy(settings)
    bad["generation"].update(change)
    with pytest.raises(ValueError, match=message):
        load_settings(write_settings(tmp_path, bad))


def test_missing_setting_is_refused(tmp_path, settings):
    bad = copy.deepcopy(settings)
    del bad["generation"]["repetition_penalty"]  # Would silently fall back to a default.
    with pytest.raises(ValueError, match="generation settings"):
        load_settings(write_settings(tmp_path, bad))


def test_every_call_gets_the_same_fixed_seed(settings):
    backend = replying("C")
    gen = generator(settings, backend)
    out = [gen.generate(MESSAGES, {**CALL, "call_id": c}) for c in ("a", "b")]
    assert [kw["seed"] for _, kw in backend.seen] == [42, 42]
    assert all(o["request"]["generation"]["seed"] == 42 for o in out)  # Recorded with the request.


# ---- The four cases the guide asks for -----------------------------------------------

def test_valid_label_is_parsed_from_new_tokens_only(settings):
    backend = replying("C")
    out = generator(settings, backend).generate(MESSAGES, CALL)
    req, res = out["request"], out["result"]
    assert set(res) == set(RESULT_FIELDS)
    assert res["status"] == "returned" and res["finish_reason"] == "eos"
    assert res["raw_text"] == "C"  # End-of-sequence token removed; input text not included.
    assert res["output_token_ids"] == tokens("C") and res["output_tokens"] == 2
    assert (res["parsed_label"], res["parse_status"]) == ("C", "valid")
    assert backend.seen[0][0] == req["input_token_ids"]  # The model read exactly the recorded input.
    assert req["rendered_text"].endswith("[assistant]")
    assert res["input_tokens"] == req["input_tokens"] == len(req["input_token_ids"])
    assert res["session_id"] == "s-test" and res["peak_gpu_memory_bytes"] == 1234


def test_invalid_paragraph_is_kept_not_repaired(settings):
    backend = replying("The answer is C")
    res = generator(settings, backend).generate(MESSAGES, CALL)["result"]
    assert res["status"] == "returned"
    assert res["raw_text"] == "The answer is C"
    assert (res["parsed_label"], res["parse_status"]) == (None, "invalid_format")
    assert len(backend.seen) == 1  # No retry.


def test_execution_error_becomes_a_record(settings):
    res = generator(settings, failing(RuntimeError("device lost"))).generate(MESSAGES, CALL)["result"]
    assert res["status"] == "exception" and res["error_type"] == "RuntimeError"
    assert res["error_message"] == "device lost"
    assert res["raw_text"] is None and res["parsed_label"] is None and res["parse_status"] is None


def test_oversized_input_is_refused_before_the_model(settings):
    backend = replying("C")
    small = {**FACTS, "context_window": 50}
    out = generator(settings, backend, small).generate(MESSAGES, CALL)
    res = out["result"]
    assert res["status"] == "context_overflow" and backend.seen == []
    assert res["input_tokens"] > 50 - 16
    assert out["request"]["input_token_ids"]  # The full input is still recorded, untruncated.


# ---- Other statuses --------------------------------------------------------------------

def test_out_of_memory_is_its_own_status(settings):
    class OutOfMemoryError(RuntimeError):  # Same class name as torch.cuda.OutOfMemoryError.
        pass
    res = generator(settings, failing(OutOfMemoryError("CUDA out of memory"))).generate(MESSAGES, CALL)["result"]
    assert res["status"] == "oom"


def test_interrupt_is_recorded(settings):
    res = generator(settings, failing(KeyboardInterrupt())).generate(MESSAGES, CALL)["result"]
    assert res["status"] == "interrupted" and res["raw_text"] is None


def test_token_limit_is_flagged(settings):
    res = generator(settings, replying("x" * 16, eos=False)).generate(MESSAGES, CALL)["result"]
    assert res["finish_reason"] == "length" and res["token_limit_reached"] is True
    assert res["parse_status"] == "invalid_format"


def test_time_limit_stop_is_a_timeout(settings):
    fast_limit = copy.deepcopy(settings)
    fast_limit["limits"]["call_time_limit_seconds"] = 0.01

    def slow(input_ids, kwargs):
        time.sleep(0.03)
        return {"output_token_ids": tokens("C", eos=False), "peak_gpu_memory_bytes": None}
    res = generator(fast_limit, slow).generate(MESSAGES, CALL)["result"]
    assert res["status"] == "timeout" and res["finish_reason"] == "time_limit"
    assert res["over_time_limit"] is True
    assert res["raw_text"] == "C" and res["parsed_label"] is None  # Kept, but not scored as an answer.


def test_call_identity_is_required(settings):
    with pytest.raises(ValueError, match="allowed_labels"):
        generator(settings, replying("C")).generate(MESSAGES, {"call_id": "x", "attempt_id": "a"})


def test_length_limits(settings):
    assert length_problem(8192, settings, 32768) is None
    assert "input cap" in length_problem(8193, settings, 32768)
    assert "context" in length_problem(100, settings, 110)


def test_environment_fingerprint_is_stable():
    a, b = environment_info(), environment_info()
    assert a["fingerprint"] == b["fingerprint"] and len(a["fingerprint"]) == 64


# ---- The real Qwen template, if its tokenizer files are already cached -------------------

def qwen_tokenizer(settings):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            settings["model"]["repo"], revision=settings["model"]["revision"], local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer files are not cached")


def test_qwen_template_uses_our_system_message_and_opens_a_turn(settings):
    tok = qwen_tokenizer(settings)
    text = render_input(tok, MESSAGES)["text"]
    assert text.startswith("<|im_start|>system\nAnswer with a label.<|im_end|>\n")
    assert "You are Qwen" not in text  # The template's default system message is replaced.
    assert text.endswith("<|im_start|>assistant\n")
    ids = render_input(tok, MESSAGES)["input_ids"]
    assert ids == tok.apply_chat_template(MESSAGES, tokenize=True, add_generation_prompt=True)["input_ids"]
