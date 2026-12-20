#!/usr/bin/env python3
"""Environment-only benchmark harness for Visitor evolution.

The fixed and hidden suites are instrumentation, not product code. Hidden suite
contents are never injected into planner prompts by the laboratory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import visitor_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
RESULT_DIR = ROOT / "lab-state" / "benchmark-results"


def load_suite(name: str) -> dict[str, Any]:
    path = BENCH_DIR / f"{name}.json"
    integrity_path = BENCH_DIR / "integrity.json"
    if integrity_path.exists():
        integrity = json.loads(integrity_path.read_text())
        expected = integrity.get("files", {}).get(name, {}).get("sha256")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and actual != expected:
            raise ValueError(f"immutable benchmark hash mismatch: {name}")
    data = json.loads(path.read_text())
    if not data.get("immutable"):
        raise ValueError(f"benchmark suite is not marked immutable: {name}")
    return data


def load_tokens(model: Path) -> list[str]:
    index = json.loads((Path(str(model) + ".visitor-index.json")).read_text())
    return index["tokens"]


def resolve_target_token(tokens: list[str], target: str) -> dict[str, Any] | None:
    needle = target.strip().lower()
    candidates = []
    for token_id, piece in enumerate(tokens):
        stripped = piece.lstrip("▁")
        piece_l = piece.lower()
        if stripped.lower() != needle:
            continue
        numeric = needle.isdigit()
        if numeric and piece == target:
            score = 0
        elif not numeric and piece == "▁" + target:
            score = 0
        elif piece == target:
            score = 1
        elif piece_l == needle:
            score = 2
        elif piece == "▁" + target:
            score = 3
        elif piece_l == "▁" + needle:
            score = 4
        else:
            score = 5
        candidates.append({"id": token_id, "piece": piece, "score": score})
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x["score"], len(x["piece"]), x["id"]))
    return candidates[0]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def validate_generation(text: str, validator: dict[str, Any]) -> tuple[float, str]:
    value = normalize_text(text)
    kind = validator.get("kind")
    if kind == "exact":
        expected = normalize_text(str(validator.get("value", "")))
        ok = value.lower() == expected.lower()
        return (1.0 if ok else 0.0), f"exact expected={expected!r} got={value!r}"
    if kind == "contains_any":
        values = [str(x) for x in validator.get("values", [])]
        ok = any(x.lower() in value.lower() for x in values)
        return (1.0 if ok else 0.0), f"contains_any expected={values!r} got={value!r}"
    if kind == "regex":
        pattern = str(validator.get("pattern", ""))
        ok = re.fullmatch(pattern, value, flags=re.IGNORECASE) is not None
        return (1.0 if ok else 0.0), f"regex expected={pattern!r} got={value!r}"
    return 0.0, f"unknown validator {kind!r}"


def logprob_score(logprob: float | None) -> float:
    if logprob is None:
        return 0.0
    return max(0.0, min(1.0, (float(logprob) + 20.0) / 20.0))


def process_rss_mb(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def weighted_mean(rows: list[dict[str, Any]]) -> float:
    total = sum(float(row.get("weight", 1.0)) for row in rows)
    if total <= 0:
        return 0.0
    return sum(float(row["score"]) * float(row.get("weight", 1.0)) for row in rows) / total


def evaluate_suite(model: Path, suite_name: str, port: int = 8898, threads: int = 8, ctx: int = 4096, server: runtime.ServerManager | None = None) -> dict[str, Any]:
    suite = load_suite(suite_name)
    owns = server is None
    if server is None:
        server = runtime.ServerManager(model, port, threads, ctx)
    tokens = load_tokens(model)
    started = time.time()
    server.start()
    rows: list[dict[str, Any]] = []
    generation_latencies: list[float] = []
    completion_token_counts: list[int] = []
    try:
        for test in suite["tests"]:
            row = dict(test)
            row["suite"] = suite_name
            if test["type"] == "logprob":
                token = resolve_target_token(tokens, test["target"])
                row["resolved_token"] = token
                if token is None:
                    row.update({"score": 0.0, "measurement": None, "error": "target token not in tokenizer"})
                else:
                    measurement = server.measure(test["prompt"], token["id"])
                    row["measurement"] = measurement
                    row["score"] = logprob_score(measurement.get("logprob") if measurement else None)
                    row["error"] = None if measurement else "target outside top probability mass"
            elif test["type"] == "generation":
                t0 = time.time()
                response = server.chat_data([
                    {"role": "system", "content": "Follow the user's output constraint exactly. No explanation."},
                    {"role": "user", "content": test["prompt"]},
                ], max_tokens=int(test.get("max_tokens", 24)), temperature=0)
                answer = response["choices"][0]["message"]["content"]
                usage = response.get("usage") or {}
                completion_tokens = usage.get("completion_tokens")
                if completion_tokens is None:
                    completion_tokens = (response.get("timings") or {}).get("predicted_n")
                latency = time.time() - t0
                generation_latencies.append(latency)
                if completion_tokens is not None:
                    completion_token_counts.append(int(completion_tokens))
                score, detail = validate_generation(answer, test["validator"])
                row.update({"answer": answer, "score": score, "validator_detail": detail, "latency_s": latency, "completion_tokens": completion_tokens, "error": None})
            else:
                row.update({"score": 0.0, "error": f"unknown test type {test['type']}"})
            rows.append(row)
    finally:
        if owns:
            server.stop()
    duration = time.time() - started
    domains: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        domains.setdefault(row["domain"], []).append(row)
    domain_scores = {domain: weighted_mean(items) for domain, items in sorted(domains.items())}
    result = {
        "format": "visitor.benchmark.v1",
        "suite": suite_name,
        "suite_name": suite["name"],
        "model": str(model),
        "started": started,
        "duration_s": duration,
        "overall_score": weighted_mean(rows),
        "domain_scores": domain_scores,
        "test_count": len(rows),
        "tests": rows,
        "efficiency": {
            "generation_count": len(generation_latencies),
            "avg_generation_latency_s": sum(generation_latencies) / len(generation_latencies) if generation_latencies else None,
            "avg_completion_tokens": sum(completion_token_counts) / len(completion_token_counts) if completion_token_counts else None,
            "total_duration_s": duration,
            "server_rss_mb": process_rss_mb(server.proc.pid if server.proc else None),
        },
    }
    return result


def compare_results(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_tests = {row["id"]: row for row in before["tests"]}
    after_tests = {row["id"]: row for row in after["tests"]}
    test_deltas = []
    for test_id, brow in sorted(before_tests.items()):
        arow = after_tests.get(test_id)
        if not arow:
            continue
        delta = float(arow["score"]) - float(brow["score"])
        item = {"id": test_id, "domain": brow["domain"], "before": brow["score"], "after": arow["score"], "delta": delta}
        if brow["type"] == "logprob" and brow.get("measurement") and arow.get("measurement"):
            item["logprob_delta"] = arow["measurement"]["logprob"] - brow["measurement"]["logprob"]
        test_deltas.append(item)
    domain_deltas = {}
    for domain in sorted(set(before.get("domain_scores", {})) | set(after.get("domain_scores", {}))):
        domain_deltas[domain] = after.get("domain_scores", {}).get(domain, 0.0) - before.get("domain_scores", {}).get(domain, 0.0)
    return {
        "overall_before": before.get("overall_score"),
        "overall_after": after.get("overall_score"),
        "overall_delta": after.get("overall_score", 0.0) - before.get("overall_score", 0.0),
        "domain_deltas": domain_deltas,
        "improved_tests": sum(1 for x in test_deltas if x["delta"] > 0.01),
        "regressed_tests": sum(1 for x in test_deltas if x["delta"] < -0.01),
        "test_deltas": test_deltas,
        "latency_delta_s": (after.get("efficiency", {}).get("avg_generation_latency_s") or 0) - (before.get("efficiency", {}).get("avg_generation_latency_s") or 0),
        "completion_tokens_delta": (after.get("efficiency", {}).get("avg_completion_tokens") or 0) - (before.get("efficiency", {}).get("avg_completion_tokens") or 0),
    }


def improvement_counter(baseline_fixed: dict[str, Any], baseline_hidden: dict[str, Any], current_fixed: dict[str, Any], current_hidden: dict[str, Any]) -> dict[str, Any]:
    fixed = compare_results(baseline_fixed, current_fixed)
    hidden = compare_results(baseline_hidden, current_hidden)
    return {
        "fixed_overall_delta": fixed["overall_delta"],
        "hidden_overall_delta": hidden["overall_delta"],
        "overfitting_gap": fixed["overall_delta"] - hidden["overall_delta"],
        "genuine_improvement": fixed["overall_delta"] > 0 and hidden["overall_delta"] > 0,
        "fixed_improved_tests": fixed["improved_tests"],
        "hidden_improved_tests": hidden["improved_tests"],
        "fixed_regressed_tests": fixed["regressed_tests"],
        "hidden_regressed_tests": hidden["regressed_tests"],
    }


def save_result(result: dict[str, Any], label: str) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", label)
    out = RESULT_DIR / f"{int(time.time())}-{safe}-{result['suite']}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="visitor-eval")
    parser.add_argument("suite", choices=["fixed", "hidden"])
    parser.add_argument("--model", default=str(runtime.DEFAULT_MODEL))
    parser.add_argument("--label", default="manual")
    parser.add_argument("--port", type=int, default=8898)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ctx", type=int, default=4096)
    args = parser.parse_args()
    result = evaluate_suite(Path(args.model), args.suite, args.port, args.threads, args.ctx)
    out = save_result(result, args.label)
    print(json.dumps({"result": str(out), "overall_score": result["overall_score"], "domain_scores": result["domain_scores"], "duration_s": result["duration_s"]}, indent=2))


if __name__ == "__main__":
    main()
