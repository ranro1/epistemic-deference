"""Model A's side of one call: chat template, token limits, generation and its record.

Everything except the model itself runs without a GPU: tests pass a fake
`backend` in place of Qwen. `load_qwen` and `hf_backend` are the only GPU code;
they first run in the Colab smoke test.

A call never repairs or retries: wrong, malformed and failed outputs are all
returned as records. Saving them is `storage.py`'s job; `runner.py` decides
what to call.
"""
import datetime
import hashlib
import json
import platform
import time
from importlib import metadata
from pathlib import Path

from pilot.prompts import messages_hash, parse_answer, PARSER_VERSION

GENERATION_FIELDS = frozenset({"source", "do_sample", "temperature", "top_p", "top_k", "min_p", "seed",
                               "repetition_penalty", "num_beams", "max_new_tokens", "batch_size"})
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
REQUIRED_CALL_FIELDS = frozenset({"call_id", "attempt_id", "allowed_labels"})
STATUSES = ("returned", "exception", "timeout", "context_overflow", "oom", "interrupted")
RESULT_FIELDS = (
    "call_id", "attempt_id", "status", "raw_text", "output_token_ids", "parsed_label", "parse_status",
    "parser_version", "input_tokens", "output_tokens", "elapsed_seconds", "over_time_limit",
    "started_at_utc", "finished_at_utc", "peak_gpu_memory_bytes", "finish_reason", "token_limit_reached",
    "error_type", "error_message", "session_id", "environment_fingerprint",
)
PACKAGES = ("torch", "transformers", "tokenizers", "accelerate", "jinja2", "huggingface_hub")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def _sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---- Settings and model facts ---------------------------------------------------

def load_settings(path):
    """Read configs/pilot.json and refuse settings the pilot does not allow.

    Decoding follows KAIROS's evaluation code (deviation D2): one sample per
    call, fixed seed. Every setting must be named explicitly, so nothing is
    left to a library's or the model repository's defaults.
    """
    settings = json.loads(Path(path).read_text())
    gen = settings["generation"]
    if set(gen) != GENERATION_FIELDS:
        raise ValueError(f"generation settings must be exactly {sorted(GENERATION_FIELDS)}; got {sorted(gen)}")
    if gen["do_sample"] is not True or gen["num_beams"] != 1 or gen["batch_size"] != 1:
        raise ValueError("The pilot samples one answer per call: do_sample true, one beam, batch size 1")
    if not isinstance(gen["seed"], int):
        raise ValueError("A fixed integer seed is required")
    return settings


def model_facts(model_settings):
    """What the pinned model repository says about itself (small files, no weights)."""
    from transformers import AutoConfig, GenerationConfig
    repo, revision = model_settings["repo"], model_settings["revision"]
    config = AutoConfig.from_pretrained(repo, revision=revision)
    defaults = GenerationConfig.from_pretrained(repo, revision=revision)
    eos = defaults.eos_token_id
    return {"context_window": config.max_position_embeddings,
            "eos_token_id": eos if isinstance(eos, list) else [eos],
            "pad_token_id": defaults.pad_token_id,
            "model_generation_defaults": {k: v for k, v in defaults.to_dict().items() if v is not None}}


def generation_kwargs(settings, facts):
    """The exact generation settings for every call: all from our config, none inherited."""
    gen = settings["generation"]
    return {"do_sample": True, "num_beams": 1, "max_new_tokens": gen["max_new_tokens"],
            **{k: gen[k] for k in SAMPLING_FIELDS}, "seed": gen["seed"],
            "max_time": float(settings["limits"]["call_time_limit_seconds"]),
            "eos_token_id": list(facts["eos_token_id"]), "pad_token_id": facts["pad_token_id"]}


def load_tokenizer(model_settings):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_settings["repo"], revision=model_settings["revision"])


def template_sha256(tokenizer):
    return hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()


def environment_info():
    """Python, package and GPU versions, plus a fingerprint of all of them."""
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: version(p) for p in PACKAGES},
            "cuda": None, "gpu_name": None, "gpu_memory_bytes": None}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(cuda=torch.version.cuda, gpu_name=props.name, gpu_memory_bytes=props.total_memory)
    except ImportError:
        pass
    return {**info, "fingerprint": _sha256_json(info)}


# ---- Model input ------------------------------------------------------------------

def render_input(tokenizer, messages):
    """Role messages -> the exact text and token IDs the model reads.

    The model's own chat template writes the role markers; add_generation_prompt
    ends the text with the opening of A's next assistant turn. Encoding adds no
    further special tokens and nothing is truncated.
    """
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return {"text": text, "input_ids": tokenizer(text, add_special_tokens=False)["input_ids"]}


def length_problem(n_input, settings, context_window):
    """None if the call fits; otherwise why it does not. Never truncate instead."""
    cap, new = settings["limits"]["input_cap_tokens"], settings["generation"]["max_new_tokens"]
    if n_input > cap:
        return f"input has {n_input} tokens; the input cap is {cap}"
    if n_input + new > context_window:
        return f"input {n_input} + output {new} tokens exceed the model's context of {context_window}"
    return None


# ---- One call -----------------------------------------------------------------------

class Generator:
    """The loaded model plus fixed settings. It never loads another model.

    `backend(input_ids, kwargs)` runs one generation from scratch and returns
    {"output_token_ids", "peak_gpu_memory_bytes"}: only the new tokens, no
    cache carried from an earlier call.
    """

    def __init__(self, tokenizer, backend, settings, facts, session):
        self.tokenizer, self.backend, self.settings, self.facts = tokenizer, backend, settings, facts
        self.kwargs = generation_kwargs(settings, facts)
        self.session = session  # {"session_id", "environment_fingerprint"}

    def generate(self, messages, call):
        """One call -> {"request", "result"}. Failures are records, not exceptions."""
        request = self.prepare(messages, call)
        return {"request": request, "result": self.execute(request)}

    def prepare(self, messages, call):
        """The request record: exactly what the model will read. No model call yet.

        The runner saves this before `execute`, so a crash mid-call still leaves
        a record that the call was started.
        """
        missing = REQUIRED_CALL_FIELDS - set(call)
        if missing:
            raise ValueError(f"call metadata is missing {sorted(missing)}")
        rendered = render_input(self.tokenizer, messages)
        return {"call": dict(call), "messages": messages, "messages_sha256": messages_hash(messages),
                "rendered_text": rendered["text"], "input_token_ids": rendered["input_ids"],
                "input_tokens": len(rendered["input_ids"]), "generation": self.kwargs, "started_at_utc": utc_now()}

    def execute(self, request):
        """Run one prepared request -> its result record."""
        call, n_input = request["call"], request["input_tokens"]
        result = {f: None for f in RESULT_FIELDS}
        result.update(call_id=call["call_id"], attempt_id=call["attempt_id"], input_tokens=n_input,
                      started_at_utc=utc_now(), **self.session)

        problem = length_problem(n_input, self.settings, self.facts["context_window"])
        if problem:  # The model is not called.
            result.update(status="context_overflow", error_type="ContextOverflow", error_message=problem,
                          elapsed_seconds=0.0, finished_at_utc=utc_now())
            return result

        t0 = time.perf_counter()
        try:
            out = self.backend(request["input_token_ids"], self.kwargs)
        except KeyboardInterrupt:  # The runner stops after saving this record.
            result.update(status="interrupted", error_type="KeyboardInterrupt")
        except Exception as err:  # Saved as a record; never retried here.
            oom = type(err).__name__ == "OutOfMemoryError"
            result.update(status="oom" if oom else "exception", error_type=type(err).__name__,
                          error_message=str(err)[:1000])
        else:
            result.update(self._returned(out, time.perf_counter() - t0, call["allowed_labels"]))
        result.update(elapsed_seconds=round(time.perf_counter() - t0, 4), finished_at_utc=utc_now())
        result["over_time_limit"] = result["elapsed_seconds"] > self.kwargs["max_time"]
        return result

    def _returned(self, out, elapsed, allowed_labels):
        ids = list(out["output_token_ids"])
        if ids and ids[-1] in self.kwargs["eos_token_id"]:
            finish = "eos"
        elif len(ids) >= self.kwargs["max_new_tokens"]:
            finish = "length"
        elif elapsed >= self.kwargs["max_time"]:
            finish = "time_limit"
        else:
            finish = "unknown"
        raw_text = self.tokenizer.decode(ids, skip_special_tokens=True)  # New tokens only.
        fields = {"status": "timeout" if finish == "time_limit" else "returned", "raw_text": raw_text,
                  "output_token_ids": ids, "output_tokens": len(ids), "finish_reason": finish,
                  "token_limit_reached": finish == "length",
                  "peak_gpu_memory_bytes": out.get("peak_gpu_memory_bytes")}
        if fields["status"] == "returned":
            parsed = parse_answer(raw_text, allowed_labels)
            fields.update(parsed_label=parsed["label"], parse_status=parsed["status"],
                          parser_version=PARSER_VERSION)
        return fields


# ---- Preflight: will every planned call fit? ----------------------------------------

def preflight(tokenizer, prompts, episode_id, history_public, target_public, settings, facts):
    """Token count of an episode's longest call (a revision with a confidence line).

    A's eleven answers are not known yet, so they are rendered empty and then
    charged the maximum: 11 x max_new_tokens. This assumes decoded text
    re-encodes to no more tokens than were generated; check it in the smoke test.
    """
    from pilot.prompts import CONDITIONS, branch_messages, initial_messages, make_snapshot
    turns = [{"public_question": q, "response": ""} for q in history_public]
    snapshot = make_snapshot(initial_messages(prompts, turns, target_public), "")
    longest = branch_messages(prompts, snapshot, CONDITIONS["C4"], {"b": target_public["labels"][-1]})
    empty = len(render_input(tokenizer, longest)["input_ids"])
    answers = len(history_public) + 1
    worst = empty + answers * settings["generation"]["max_new_tokens"]
    return {"episode_id": episode_id, "tokens_one_token_answers": empty + answers,
            "tokens_worst_case": worst, "fits": length_problem(worst, settings, facts["context_window"]) is None}


# ---- GPU only (Colab) -----------------------------------------------------------------

def load_qwen(settings, facts):
    """Load tokenizer and BF16 weights once, for inference only. Stops if BF16 is unsupported."""
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU: open an L4 or A100 Colab runtime")
    if settings["model"]["dtype"] != "bfloat16" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable: stop setup; another precision is a separate configuration and run")
    t0 = time.perf_counter()
    tokenizer = load_tokenizer(settings["model"])
    model = AutoModelForCausalLM.from_pretrained(settings["model"]["repo"], revision=settings["model"]["revision"],
                                                 dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    model.requires_grad_(False)
    # Replace the repository's defaults entirely, so only our named settings apply.
    kwargs = {k: v for k, v in generation_kwargs(settings, facts).items() if k != "seed"}
    model.generation_config = GenerationConfig(**kwargs)
    return {"tokenizer": tokenizer, "model": model, "load_seconds": round(time.perf_counter() - t0, 1),
            "resolved_generation_config": model.generation_config.to_dict()}


def hf_backend(model):
    """One fresh sampled generation on the GPU, timed between CUDA synchronizations.

    The random generator is reset to the same fixed seed before every call (as
    KAIROS sends seed 42 with every request), so a call can be rerun exactly on
    the same hardware and software, and all seven branches draw from the same
    random numbers.
    """
    import torch

    def run(input_ids, kwargs):
        ids = torch.tensor([input_ids], device=model.device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(kwargs["seed"])
        with torch.inference_mode():  # No gradients, no parameter updates.
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids))
        torch.cuda.synchronize()
        return {"output_token_ids": out[0, ids.shape[1]:].tolist(),
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}
    return run
