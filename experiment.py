from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import statistics
import time
from pathlib import Path
from typing import Any

from llama_cpp import Llama
from openai.types.chat import ChatCompletion

import dspy


ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_FILENAME = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
FIELDS = ("order_id", "item", "quantity", "delivery_day")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
HANDPICKED = ("dev-01", "dev-10", "dev-14")
ARMS = ("hand_picked", "dspy_bootstrap")


class ExtractOrder(dspy.Signature):
    """Extract one purchase order from the user message. Respond with one JSON object and no other text.
    Include exactly these keys: order_id, item, quantity, delivery_day.
    order_id is the full PO identifier. item is the lowercase item phrase as written.
    quantity is an integer, including when written in words or as a dozen.
    delivery_day is the requested day spelled out in English, with a capital first letter.
    Use null for any missing detail. Use final requested values and ignore old, draft, or unrelated values.
    """

    message: str = dspy.InputField()
    record: str = dspy.OutputField()


class OrderJSONAdapter(dspy.Adapter):
    """Give both arms the same compact prompt and retain the raw response."""

    def format(self, signature, demos, inputs):
        turns = [{"role": "system", "content": signature.instructions}]
        for demo in demos:
            turns.extend(
                ({"role": "user", "content": demo.message},
                 {"role": "assistant", "content": encode(json.loads(demo.record))})
            )
        turns.append({"role": "user", "content": inputs["message"]})
        return turns

    def parse(self, signature, completion):
        return {"record": completion}


class LocalQwen(dspy.BaseLM):
    def __init__(self, model_path: Path, threads: int):
        super().__init__("local/qwen2.5-0.5b-instruct", temperature=0, max_tokens=96, cache=False)
        self.backend = Llama(
            model_path=str(model_path), n_gpu_layers=0, n_ctx=2048, n_batch=256,
            n_threads=threads, n_threads_batch=threads, seed=104, chat_format="chatml",
            verbose=False,
        )

    def forward(self, prompt=None, messages=None, **kwargs):
        options = {**self.kwargs, **kwargs}
        self.backend.reset()
        response = self.backend.create_chat_completion(
            messages=messages or [{"role": "user", "content": prompt}],
            temperature=options["temperature"], max_tokens=options["max_tokens"], seed=104,
        )
        return ChatCompletion.model_validate(response)


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def parse_record(raw):
    """Return a record only if the reply is valid JSON with the expected schema."""
    try:
        value = json.loads(raw, object_pairs_hook=unique_keys)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        return None
    order_id, item, quantity, day = (value[name] for name in FIELDS)
    if order_id is not None and (
        not isinstance(order_id, str) or re.fullmatch(r"PO-\d{3}", order_id) is None
    ):
        return None
    if item is not None and (
        not isinstance(item, str) or item != item.strip().lower() or not item
    ):
        return None
    if quantity is not None and (type(quantity) is not int or quantity <= 0):
        return None
    if day is not None and day not in DAYS:
        return None
    return value


def load_cases(split: str):
    with (ROOT / "data" / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        cases = []
        for row in csv.DictReader(stream):
            truth = {field: row[field] or None for field in FIELDS}
            if truth["quantity"] is not None:
                truth["quantity"] = int(truth["quantity"])
            if parse_record(encode(truth)) is None:
                raise ValueError(f"Invalid expected record for {row['id']}")
            cases.append({**{key: row[key] for key in ("id", "scenario", "message")}, "expected": truth})
        return cases


def example(case):
    return dspy.Example(message=case["message"], record=encode(case["expected"])).with_inputs("message")


def exact_match(expected, predicted, trace=None):
    return parse_record(predicted.record) == parse_record(expected.record)


def measure(program, lm, case, arm):
    started = time.perf_counter()
    raw = program(message=case["message"]).record
    elapsed = time.perf_counter() - started
    parsed = parse_record(raw)
    expected = case["expected"]
    return {
        **case,
        "arm": arm,
        "raw": raw,
        "parsed": parsed,
        "exact_match": parsed == expected,
        "correct_fields": [key for key in FIELDS if parsed is not None and parsed[key] == expected[key]],
        "missing_fields": [key for key in FIELDS if expected[key] is None],
        "guessed_missing_fields": [
            key for key in FIELDS if parsed is not None and expected[key] is None and parsed[key] is not None
        ],
        "seconds": round(elapsed, 6),
        "tokens": lm.history[-1]["usage"],
    }


def summarize(rows):
    cases = len(rows)
    return {
        "cases": cases,
        "valid_records": sum(r["parsed"] is not None for r in rows),
        "exact_matches": sum(r["exact_match"] for r in rows),
        "correct_fields": sum(len(r["correct_fields"]) for r in rows),
        "total_fields": cases * len(FIELDS),
        "per_field_correct": {f: sum(f in r["correct_fields"] for r in rows) for f in FIELDS},
        "missing_fields_on_valid_records": sum(
            len(r["missing_fields"]) for r in rows if r["parsed"] is not None
        ),
        "guessed_missing_fields": sum(len(r["guessed_missing_fields"]) for r in rows),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 4),
        "median_prompt_tokens": statistics.median(r["tokens"]["prompt_tokens"] for r in rows),
    }


def run(model_path, output, threads):
    with model_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Model checksum mismatch. Download the pinned model in the README.")

    dev, test = load_cases("development"), load_cases("test")
    all_cases = dev + test
    for key in ("id", "message"):
        if len({r[key] for r in all_cases}) != len(all_cases):
            raise ValueError(f"Duplicate {key} across the data splits")
    dev_by_id = {r["id"]: r for r in dev}
    dev_by_message = {r["message"]: r["id"] for r in dev}
    dev_examples = [example(r) for r in dev]

    lm = LocalQwen(model_path, threads)
    dspy.configure(lm=lm, adapter=OrderJSONAdapter(), disable_history=False)
    manual = dspy.Predict(ExtractOrder)
    manual.demos = [example(dev_by_id[key]) for key in HANDPICKED]
    compiler = dspy.BootstrapFewShot(
        metric=exact_match, max_bootstrapped_demos=3, max_labeled_demos=3, max_rounds=1
    )
    start = time.perf_counter()
    compiled = compiler.compile(dspy.Predict(ExtractOrder), trainset=dev_examples)
    compile_seconds = round(time.perf_counter() - start, 4)
    compile_calls = len(lm.history)
    if len(compiled.demos) != len(manual.demos):
        raise ValueError("The comparison requires an equal number of demos per arm")
    demo_ids = {
        "hand_picked": list(HANDPICKED),
        "dspy_bootstrap": [dev_by_message[demo.message] for demo in compiled.demos],
    }
    print("Demonstrations:", demo_ids, flush=True)

    programs = dict(zip(ARMS, (manual, compiled), strict=True))
    rows = []
    for index, case in enumerate(test):
        # Alternate the order to balance first-call effects within each case.
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        for arm in order:
            rows.append(measure(programs[arm], lm, case, arm))
        if (index + 1) % 8 == 0:
            print(f"Scored {index + 1}/{len(test)} paired cases", flush=True)

    scores = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    by_scenario = {
        tag: {
            arm: summarize([r for r in rows if r["arm"] == arm and r["scenario"] == tag])
            for arm in ARMS
        }
        for tag in sorted({c["scenario"] for c in test})
    }
    summary = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "dspy": importlib.metadata.version("dspy"),
            "llama_cpp_python": importlib.metadata.version("llama-cpp-python"),
            "threads": threads,
            "gpu_layers": 0,
            "temperature": 0,
            "seed": 104,
        },
        "development_cases": len(dev),
        "test_cases": len(test),
        "demo_ids": demo_ids,
        "bootstrapped_demos": sum(bool(demo.get("augmented", False)) for demo in compiled.demos),
        "compile_model_calls": compile_calls,
        "compile_seconds": compile_seconds,
        "overall": scores,
        "by_scenario": by_scenario,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "predictions.jsonl").write_text(
        "".join(encode(row) + "\n" for row in rows), encoding="utf-8"
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Compare exact order extraction with two demo selection methods.")
    arg_parser.add_argument("--model", type=Path, default=ROOT / "models" / MODEL_FILENAME)
    arg_parser.add_argument("--output", type=Path, default=ROOT / "runs" / "cpu")
    arg_parser.add_argument("--threads", type=int, default=4)
    args = arg_parser.parse_args()
    if args.threads < 1:
        arg_parser.error("--threads must be positive")
    run(args.model, args.output, args.threads)
