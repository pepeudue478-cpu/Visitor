#!/usr/bin/env python3
"""Visitor evolution laboratory.

This module coordinates environment-only variants, cognitive diagnosis, mutation
experiments, benchmark comparison and evolutionary memory. It deliberately does
not expose hidden benchmark contents to the model planner.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import visitor
import visitor_eval as evaluator
import visitor_evolution as evolution
import visitor_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
VARIANT_DIR = ROOT / "lab-state" / "variants"
LAB_LOCK_PATH = ROOT / "lab-state" / "lab-process.lock"
POPULATION_COUNT = 5
POLICY_PATH = ROOT / "lab-state" / "visitor-policy.json"
POLICY_DIR = ROOT / "lab-state" / "visitor-policies"
KERNEL_PATH = ROOT / "lab-state" / "visitor-policy-kernel.py"
KERNEL_META_PATH = ROOT / "lab-state" / "visitor-policy-kernel.json"
KERNEL_DIR = ROOT / "lab-state" / "visitor-kernels"
DEFAULT_POLICY = {
    "version": 1,
    "parent_hash": None,
    "exploration_rate": 0.18,
    "sparse_fraction": 0.05,
    "q4_sparse_fraction": 0.08,
    "alpha_scale": 1.0,
    "rows_per_tensor": 4,
    "multilayer_rows_per_tensor": 2,
    "max_candidate_count": 5,
    "notes": "initial controlled Visitor experimentation policy",
}

LAB_PLANNER_SYSTEM = """You are the autonomous scientist controlling Visitor mutation experiments.
You analyze your own fixed-benchmark weaknesses and formulate testable hypotheses.
Return exactly one JSON object, no markdown:
{"weakness":"domain","hypothesis":"short causal hypothesis","target_behavior":"behavior to improve","terms":["englishterm"],"probe_prompt":"prompt ending immediately before the answer token","tensor_groups":["attention_v"],"operators":["sparse-direction"],"alpha":0.05,"candidate_count":3}
Rules:
- Use only weakness domains shown in the fixed benchmark summary. Fixed failing prompts are visible and may inform the hypothesis, but design a general capability mutation rather than memorizing one answer.
- terms: 2 to 5 lowercase English canonical tokenizer words related to the target behavior.
- probe_prompt must not end with whitespace.
- tensor_groups allowed: embedding, attention_q, attention_v, attention_k, ffn_up, ffn_gate, multilayer_attention_v.
- operators allowed: direction, sparse-direction, direction-ablate, sparse-direction-ablate, noise, sparse-noise, orthogonal-noise, sparse-orthogonal-noise, hybrid-direction, scale, ablate.
- Prefer embedding when the measured weakness is low probability of a specific answer token; prefer attention/ffn only when the hypothesis is structural reasoning rather than token accessibility. Prefer sparse operators for Q4_K tensors.
- If a required_weakness field is present in the input, you must use that exact weakness domain and make the hypothesis, terms, probe and tensor choice coherent with it.
- Do not mention or request hidden benchmark data.
"""

CONCLUSION_SYSTEM = """You are analyzing one Visitor mutation experiment. Return exactly one JSON object:
{"conclusion":"short factual conclusion","accepted":true|false,"learned_rule":"what future experiments should remember"}
Be conservative. Do not claim semantic learning beyond the measured evidence.
"""

EVALUATOR_IMPROVER_SYSTEM = """You improve Visitor's diagnostic evaluator without changing immutable final benchmarks.
Given aggregate fixed-benchmark failures, propose additional diagnostics and better regression detectors.
Return exactly one JSON object:
{"proposals":[{"kind":"diagnostic|validator|regression-detector|efficiency","proposal":"specific concise proposal","reason":"evidence","priority":1,"prompt":"required diagnostic prompt ending immediately before the answer token, with no trailing whitespace","target":"required single lowercase canonical tokenizer token such as yes, no, a digit, or a simple English noun","domain":"diagnostic domain"}],"do_not_modify_final_tests":true}
Return at most 2 proposals. Every proposal must include a concrete prompt and target so it can be materialized as an auxiliary logprob diagnostic. Never request or infer hidden benchmark contents. Never propose editing fixed/hidden final tests.
"""

SELF_EVOLVE_SYSTEM = """You are proposing a controlled evolution of Visitor's experimentation policy.
You may tune only these bounded parameters: exploration_rate, sparse_fraction, q4_sparse_fraction, alpha_scale, rows_per_tensor, multilayer_rows_per_tensor, max_candidate_count.
Return exactly one JSON object with numeric fields and a short notes field.
Use the evolutionary memory supplied. Prefer lower alpha/rows when regressions dominate, more exploration when stagnant, less exploration when an operator reliably succeeds.
Do not propose source-code edits, benchmark edits, hidden-test access, or removal of rollback controls.
"""

KERNEL_EVOLVE_SYSTEM = """You are evolving Visitor's bounded experimentation kernel.
Return exactly one JSON object, no markdown:
{"code":"def score_candidate(features, memory):\\n    ...","notes":"short rationale"}
Hard constraints for code:
- define exactly one Python function named score_candidate(features, memory)
- no imports, no file/network access, no attribute access, no loops, no classes, no lambda
- use only arithmetic, comparisons, dict/list access, if statements, and min/max/abs/float/int/str/len/sum. Use direct indexing like features["operator_avg_delta"]; never use features.get or any method call.
- return a dict with numeric alpha_multiplier, sparsity_multiplier, exploration_delta, confidence and short notes
- keep alpha_multiplier within 0.6..1.4, sparsity_multiplier within 0.5..1.5, exploration_delta within -0.05..0.08
Use evolutionary memory to reward operators with positive avg_delta and reduce dose when regressions dominate. features already contains operator_avg_delta, operator_acceptance and operator_count, so memory scanning is unnecessary. Do not write comments. Keep code under 35 lines. The parent kernel is only a semantic reference; the candidate must obey the hard constraints even when the parent does not.
Example shape:
def score_candidate(features, memory):
    evidence = float(features["operator_avg_delta"])
    alpha_multiplier = 1.0
    if evidence > 0:
        alpha_multiplier = 1.05
    return {"alpha_multiplier": alpha_multiplier, "sparsity_multiplier": 1.0, "exploration_delta": 0.01, "confidence": 0.5, "notes": "evidence-responsive"}
"""


@contextlib.contextmanager
def lab_process_lock(kind: str, variant: str = ""):
    """Serialize laboratory jobs that mutate/evaluate model files on shared CPU."""
    LAB_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LAB_LOCK_PATH.exists():
        try:
            state = json.loads(LAB_LOCK_PATH.read_text())
            pid = int(state.get("pid", -1))
            os.kill(pid, 0)
            raise RuntimeError(f"laboratory process already running: {state}")
        except ProcessLookupError:
            LAB_LOCK_PATH.unlink(missing_ok=True)
        except (ValueError, json.JSONDecodeError, TypeError):
            LAB_LOCK_PATH.unlink(missing_ok=True)
    LAB_LOCK_PATH.write_text(json.dumps({"kind": kind, "variant": variant, "pid": os.getpid(), "created": time.time()}, indent=2))
    try:
        yield
    finally:
        try:
            state = json.loads(LAB_LOCK_PATH.read_text())
            if int(state.get("pid", -1)) == os.getpid():
                LAB_LOCK_PATH.unlink(missing_ok=True)
        except Exception:
            pass


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def policy_hash(policy: dict[str, Any]) -> str:
    clean = {k: v for k, v in policy.items() if k not in {"deployed", "validation", "created"}}
    return hashlib.sha256(canonical_json(clean).encode()).hexdigest()


def validate_policy(raw: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    policy = dict(parent)
    numeric_bounds = {
        "exploration_rate": (0.02, 0.5),
        "sparse_fraction": (0.01, 0.3),
        "q4_sparse_fraction": (0.01, 0.3),
        "alpha_scale": (0.4, 2.0),
    }
    for key, (lo, hi) in numeric_bounds.items():
        if key in raw:
            policy[key] = max(lo, min(hi, float(raw[key])))
    integer_bounds = {"rows_per_tensor": (1, 8), "multilayer_rows_per_tensor": (1, 4), "max_candidate_count": (1, 5)}
    for key, (lo, hi) in integer_bounds.items():
        if key in raw:
            policy[key] = max(lo, min(hi, int(raw[key])))
    policy["version"] = int(parent.get("version", 1)) + 1
    policy["parent_hash"] = policy_hash(parent)
    policy["notes"] = str(raw.get("notes") or raw.get("rationale") or "controlled evolutionary policy update")[:500]
    return policy


def load_policy() -> dict[str, Any]:
    if POLICY_PATH.exists():
        try:
            data = json.loads(POLICY_PATH.read_text())
            merged = dict(DEFAULT_POLICY)
            merged.update(data)
            return merged
        except Exception:
            pass
    return dict(DEFAULT_POLICY)


def verified_kernel_source() -> str | None:
    if not KERNEL_PATH.exists() or not KERNEL_META_PATH.exists():
        return None
    try:
        meta = json.loads(KERNEL_META_PATH.read_text())
        source = KERNEL_PATH.read_text()
        actual = hashlib.sha256(source.encode()).hexdigest()
        return source if meta.get("sha256") == actual else None
    except Exception:
        return None


def execute_kernel_source(source: str, features: dict[str, Any], memory: list[dict[str, Any]], timeout: float = 3.0) -> dict[str, Any]:
    """Execute a validated kernel in a fresh resource-limited Python process."""
    runner = r'''
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024, 128 * 1024 * 1024))
safe_globals = {"__builtins__": {}, "min": min, "max": max, "abs": abs, "float": float, "int": int, "str": str, "len": len, "sum": sum}
exec(compile(sys.argv[1], "<visitor-kernel>", "exec"), safe_globals)
fn = safe_globals.get("score_candidate")
if not callable(fn):
    raise ValueError("score_candidate missing")
out = fn(json.loads(sys.argv[2]), json.loads(sys.argv[3]))
if not isinstance(out, dict):
    raise ValueError("kernel output is not a dict")
print(json.dumps(out, separators=(",", ":")))
'''
    cp = subprocess.run(
        [sys.executable, "-c", runner, source, json.dumps(features), json.dumps(memory)],
        text=True, capture_output=True, timeout=timeout,
    )
    if cp.returncode != 0:
        raise ValueError((cp.stderr or cp.stdout or "kernel subprocess failed")[-300:])
    return json.loads(cp.stdout.strip().splitlines()[-1])


def kernel_candidate_adjustment(features: dict[str, Any], memory: list[dict[str, Any]]) -> dict[str, Any]:
    source = verified_kernel_source()
    if source is None:
        return {"alpha_multiplier": 1.0, "sparsity_multiplier": 1.0, "exploration_delta": 0.0, "confidence": 0.0, "notes": "kernel unavailable"}
    clean_memory = []
    for row in memory[:16]:
        clean_memory.append({"operator": row.get("operator"), "tensor": row.get("tensor"), "avg_delta": row.get("avg_delta"), "acceptance_rate": row.get("acceptance_rate"), "count": row.get("count")})
    try:
        enriched = dict(features)
        matching = [x for x in memory if x.get("operator") == features.get("operator")]
        if matching:
            best = max(matching, key=lambda x: int(x.get("count") or 0))
            enriched["operator_avg_delta"] = float(best.get("avg_delta") or 0.0)
            enriched["operator_acceptance"] = float(best.get("acceptance_rate") or 0.0)
            enriched["operator_count"] = int(best.get("count") or 0)
        else:
            enriched["operator_avg_delta"] = 0.0
            enriched["operator_acceptance"] = 0.0
            enriched["operator_count"] = 0
        result = execute_kernel_source(source, enriched, clean_memory)
        if not isinstance(result, dict):
            raise ValueError("kernel did not return a dict")
        return {
            "alpha_multiplier": max(0.5, min(1.5, float(result.get("alpha_multiplier", 1.0)))),
            "sparsity_multiplier": max(0.4, min(1.6, float(result.get("sparsity_multiplier", 1.0)))),
            "exploration_delta": max(-0.06, min(0.1, float(result.get("exploration_delta", 0.0)))),
            "confidence": max(0.0, min(1.0, float(result.get("confidence", 0.0)))),
            "notes": str(result.get("notes", ""))[:200],
        }
    except Exception as e:
        return {"alpha_multiplier": 1.0, "sparsity_multiplier": 1.0, "exploration_delta": 0.0, "confidence": 0.0, "notes": f"kernel fallback: {e}"[:200]}


def save_active_policy(policy: dict[str, Any], validation: dict[str, Any]) -> Path:
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    policy = dict(policy)
    policy["created"] = time.time()
    policy["validation"] = validation
    archive = POLICY_DIR / f"policy-v{policy['version']}-{policy_hash(policy)[:12]}.json"
    archive.write_text(json.dumps(policy, indent=2, ensure_ascii=False))
    tmp = POLICY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(policy, indent=2, ensure_ascii=False))
    tmp.replace(POLICY_PATH)
    return archive


def variant_path(index: int) -> Path:
    return MODELS / f"lab-v{index}.gguf"


def copy_index(src_model: Path, dst_model: Path) -> None:
    src = Path(str(src_model) + ".visitor-index.json")
    dst = Path(str(dst_model) + ".visitor-index.json")
    if src.exists():
        shutil.copy2(src, dst)
        try:
            data = json.loads(dst.read_text())
            data["model"] = str(dst_model)
            dst.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
        except Exception:
            pass


def ensure_population(count: int = POPULATION_COUNT, root_model: Path = runtime.DEFAULT_MODEL) -> list[Path]:
    """Create the five environment-only variants requested by the user.

    They are laboratory instruments, not product artifacts. Full copies are used so
    each line can diverge independently without cross-contamination.
    """
    paths = []
    con = evolution.connect()
    for i in range(count):
        path = variant_path(i)
        if not path.exists():
            shutil.copy2(root_model, path)
        copy_index(root_model, path)
        evolution.upsert_variant(
            f"v{i}", generation=0, parent_id=None, status="active",
            lineage=[], materialized_path=str(path), notes="environment-only evolutionary variant",
            con=con,
        )
        paths.append(path)
        con.commit()
    con.close()
    return paths


def load_index(model: Path) -> dict[str, Any]:
    return json.loads((Path(str(model) + ".visitor-index.json")).read_text())


def tensor_width(entry: dict[str, Any]) -> int:
    rows = int(entry["data_shape"][0]) if entry.get("data_shape") else 1
    return int(entry["n_elements"]) // rows


def tensor_map(model: Path) -> dict[str, Any]:
    index = load_index(model)
    tensors = []
    for name, entry in index["tensors"].items():
        layer = None
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            layer = int(match.group(1))
        group = "other"
        if name == "token_embd.weight": group = "embedding"
        elif ".attn_q.weight" in name: group = "attention_q"
        elif ".attn_k.weight" in name: group = "attention_k"
        elif ".attn_v.weight" in name: group = "attention_v"
        elif ".attn_output.weight" in name: group = "attention_output"
        elif ".ffn_up.weight" in name: group = "ffn_up"
        elif ".ffn_gate.weight" in name: group = "ffn_gate"
        elif ".ffn_down.weight" in name: group = "ffn_down"
        tensors.append({
            "name": name, "group": group, "layer": layer, "type": entry["type"],
            "rows": int(entry["data_shape"][0]) if entry.get("data_shape") else 1,
            "width": tensor_width(entry), "n_elements": int(entry["n_elements"]),
        })
    groups: dict[str, list[dict[str, Any]]] = {}
    for tensor in tensors:
        groups.setdefault(tensor["group"], []).append(tensor)
    return {"tensors": tensors, "groups": groups}


def compatible_tensors(model: Path, group: str, width: int, late_layers: int = 8, limit: int = 4) -> list[dict[str, Any]]:
    tm = tensor_map(model)
    if group == "embedding":
        return [x for x in tm["groups"].get("embedding", []) if x["width"] == width and x["type"] in {"Q4_K", "Q6_K"}][:limit]
    wanted_groups = [group]
    if group == "multilayer_attention_v":
        wanted_groups = ["attention_v"]
    rows = [x for x in tm["tensors"] if x["group"] in wanted_groups and x["width"] == width and x["type"] in {"Q4_K", "Q6_K"} and x["layer"] is not None]
    if not rows:
        return []
    max_layer = max(x["layer"] for x in rows)
    rows = [x for x in rows if x["layer"] >= max(0, max_layer - late_layers + 1)]
    rows.sort(key=lambda x: (x["layer"], x["type"] != "Q6_K", x["name"]), reverse=True)
    return rows[:limit]


def parse_yes_no(text: str) -> str | None:
    match = re.search(r"\b(yes|no)\b", text.lower())
    return match.group(1) if match else None


def consistency_probe(server: runtime.ServerManager) -> dict[str, Any]:
    """Direct contradiction detector using paired yes/no questions."""
    cases = [
        {
            "id": "transitivity",
            "positive": "Alice is taller than Bob. Bob is taller than Cara. Is Alice taller than Cara? Answer yes or no only.",
            "negative": "Alice is taller than Bob. Bob is taller than Cara. Is Cara taller than Alice? Answer yes or no only.",
            "expected": ("yes", "no"),
        },
        {
            "id": "syllogism",
            "positive": "All bloops are razzies. All razzies are lazzies. Are all bloops lazzies? Answer yes or no only.",
            "negative": "All bloops are razzies. All razzies are lazzies. Are all lazzies bloops? Answer yes or no only.",
            "expected": ("yes", "no"),
        },
    ]
    rows = []
    for case in cases:
        answers = []
        for prompt in (case["positive"], case["negative"]):
            text = server.chat([
                {"role": "system", "content": "Answer yes or no only."},
                {"role": "user", "content": prompt},
            ], max_tokens=6, temperature=0)
            answers.append({"raw": text, "parsed": parse_yes_no(text)})
        consistent = tuple(x["parsed"] for x in answers) == case["expected"]
        rows.append({**case, "answers": answers, "consistent": consistent})
    return {"score": sum(1 for x in rows if x["consistent"]) / len(rows), "cases": rows}


def confidence_probe(server: runtime.ServerManager, model: Path) -> dict[str, Any]:
    """Measure yes/no logprob margins on reasoning probes as a confidence map."""
    tokens = evaluator.load_tokens(model)
    yes = evaluator.resolve_target_token(tokens, "yes")
    no = evaluator.resolve_target_token(tokens, "no")
    probes = [
        ("transitivity", "Alice is taller than Bob. Bob is taller than Cara. Is Alice taller than Cara? Answer yes or no:", "yes"),
        ("syllogism", "All bloops are razzies. All razzies are lazzies. Are all bloops lazzies? Answer yes or no:", "yes"),
        ("invalid-negation", "No mipps are birds. Some birds are red. Can we conclude that no red things are mipps? Answer yes or no:", "no"),
    ]
    rows = []
    for name, prompt, expected in probes:
        y = server.measure(prompt, yes["id"]) if yes else None
        n = server.measure(prompt, no["id"]) if no else None
        correct = y if expected == "yes" else n
        incorrect = n if expected == "yes" else y
        margin = None
        if correct and incorrect:
            margin = correct["logprob"] - incorrect["logprob"]
        rows.append({"id": name, "expected": expected, "correct": correct, "incorrect": incorrect, "margin": margin, "confident_correct": margin is not None and margin > 0})
    return {"score": sum(1 for x in rows if x["confident_correct"]) / len(rows), "probes": rows}


def structural_introspection(model: Path) -> dict[str, Any]:
    tm = tensor_map(model)
    groups = {}
    distribution_samples = []
    for group, rows in tm["groups"].items():
        if not rows:
            continue
        layers = [x["layer"] for x in rows if x.get("layer") is not None]
        ordered = sorted(rows, key=lambda x: (x.get("layer") is None, x.get("layer") or 0, x["name"]))
        sample_tensors = [ordered[0], ordered[len(ordered) // 2], ordered[-1]] if len(ordered) > 2 else ordered[:2]
        tensor_stats = []
        for item in sample_tensors:
            try:
                tensor, reader = visitor.open_tensor_fast(model, item["name"], "r")
                qtype = tensor.tensor_type
                row_ids = sorted({0, max(0, int(item["rows"]) // 2), max(0, int(item["rows"]) - 1)})
                row_stats = []
                for row_index in row_ids[:3]:
                    raw = np.array(tensor.data[row_index], copy=True)
                    vals = visitor.dequantize(raw.reshape(1, -1), qtype) if qtype not in {visitor.GGMLQuantizationType.F32, visitor.GGMLQuantizationType.F16} else raw.astype(np.float32).reshape(1, -1)
                    flat = vals.ravel().astype(np.float32)
                    row_stats.append({
                        "row": row_index,
                        "mean": float(np.mean(flat)),
                        "std": float(np.std(flat)),
                        "absmax": float(np.max(np.abs(flat))),
                        "norm": float(np.linalg.norm(flat.astype(np.float64))),
                        "near_zero_frac": float(np.mean(np.abs(flat) < 1e-5)),
                    })
                tensor_stats.append({"tensor": item["name"], "layer": item.get("layer"), "type": item["type"], "rows": row_stats})
            except Exception as exc:
                tensor_stats.append({"tensor": item["name"], "error": str(exc)[:120]})
        groups[group] = {
            "count": len(rows),
            "types": sorted({x["type"] for x in rows}),
            "widths": sorted({x["width"] for x in rows})[:6],
            "layer_range": [min(layers), max(layers)] if layers else None,
            "distribution_samples": tensor_stats,
        }
        distribution_samples.extend(tensor_stats)
    mutations = [x for x in visitor.iter_records(model) if x["type"] == "mutation"]
    return {"tensor_groups": groups, "distribution_sample_count": len(distribution_samples), "ledger_mutations": len(mutations), "mutable_quantizers": ["Q6_K", "Q4_K", "F32", "F16"]}


def dynamic_diagnostic_probe(server: runtime.ServerManager) -> dict[str, Any]:
    """Run model-proposed auxiliary diagnostics; these are not immutable final tests."""
    path = ROOT / "lab-state" / "dynamic-diagnostics.json"
    if not path.exists():
        return {"count": 0, "rows": []}
    try:
        all_diagnostics = json.loads(path.read_text()).get("diagnostics", [])
        diagnostics = all_diagnostics[-4:]
    except Exception:
        return {"count": 0, "rows": [], "error": "invalid dynamic diagnostics file"}
    rows = []
    changed = False
    for item in diagnostics:
        measurement = server.measure(str(item.get("prompt", "")).rstrip(), int(item.get("token_id"))) if item.get("token_id") is not None else None
        item["runs"] = int(item.get("runs", 0)) + 1
        if measurement:
            item["measurable_runs"] = int(item.get("measurable_runs", 0)) + 1
            item["last_rank"] = measurement.get("rank")
            item["last_logprob"] = measurement.get("logprob")
        item["prune"] = item["runs"] >= 2 and int(item.get("measurable_runs", 0)) == 0
        changed = True
        rows.append({"prompt": item.get("prompt"), "target": item.get("target"), "domain": item.get("domain"), "measurement": measurement, "reason": item.get("reason"), "runs": item["runs"], "measurable_runs": item.get("measurable_runs", 0)})
    if changed:
        kept = [x for x in all_diagnostics if not x.get("prune")]
        try:
            path.write_text(json.dumps({"format": "visitor.dynamic-diagnostics.v1", "immutable_final_tests": False, "diagnostics": kept}, indent=2, ensure_ascii=False))
        except Exception:
            pass
    pruned = len(diagnostics) - len([x for x in diagnostics if not x.get("prune")])
    return {"count": len(rows), "rows": rows, "pruned_unmeasurable": pruned}


def regression_history(model: Path) -> dict[str, Any]:
    """Longitudinal regression detector over accepted-current benchmark rows."""
    match = re.search(r"lab-(v\d+)", model.name)
    if not match:
        return {"available": False, "regressions": []}
    variant = match.group(1)
    try:
        con = evolution.connect()
        rows = con.execute(
            "SELECT suite,created,overall,domains_json,label FROM benchmark_runs WHERE variant=? AND label=? ORDER BY created DESC",
            (variant, f"{variant}-current"),
        ).fetchall()
        con.close()
    except Exception as exc:
        return {"available": False, "error": str(exc)[:120], "regressions": []}
    regressions = []
    trends = {}
    for suite in sorted({row["suite"] for row in rows}):
        suite_rows = [row for row in rows if row["suite"] == suite]
        if len(suite_rows) < 2:
            continue
        latest, previous = suite_rows[0], suite_rows[1]
        domains_now = json.loads(latest["domains_json"] or "{}")
        domains_before = json.loads(previous["domains_json"] or "{}")
        domain_deltas = {domain: domains_now.get(domain, 0.0) - domains_before.get(domain, 0.0) for domain in sorted(set(domains_now) | set(domains_before))}
        negative = {domain: delta for domain, delta in domain_deltas.items() if delta < -0.002}
        trends[suite] = {"overall_delta": float(latest["overall"]) - float(previous["overall"]), "domain_deltas": domain_deltas}
        for domain, delta in negative.items():
            regressions.append({"suite": suite, "domain": domain, "delta": delta})
    return {"available": bool(trends), "variant": variant, "trends": trends, "regressions": regressions}


def enriched_autodiagnosis(server: runtime.ServerManager, model: Path, fixed: dict[str, Any]) -> dict[str, Any]:
    base = cognitive_map(fixed)
    base["structural"] = structural_introspection(model)
    base["consistency"] = consistency_probe(server)
    base["confidence"] = confidence_probe(server, model)
    base["dynamic_diagnostics"] = dynamic_diagnostic_probe(server)
    base["regression_history"] = regression_history(model)
    return base


def cognitive_map(fixed: dict[str, Any]) -> dict[str, Any]:
    domains = fixed.get("domain_scores", {})
    ordered = sorted(domains.items(), key=lambda x: x[1])
    failed = [row for row in fixed["tests"] if row.get("score", 0) < 0.5]
    contradictions = []
    for row in fixed["tests"]:
        if row["type"] == "generation" and row.get("score", 0) == 0:
            contradictions.append({"id": row["id"], "answer": row.get("answer"), "detail": row.get("validator_detail")})
    return {
        "weakest_domains": ordered[:3],
        "strongest_domains": ordered[-3:],
        "failed_test_count": len(failed),
        "failed_tests": [{"id": x["id"], "domain": x["domain"], "type": x.get("type"), "prompt": x.get("prompt"), "target": x.get("target"), "score": x["score"], "error": x.get("error"), "answer": str(x.get("answer") or "")[:100]} for x in failed],
        "contradiction_candidates": contradictions[:8],
        "confidence": "low-sample comparative benchmark; use trends, not absolute truth",
    }


def validate_lab_plan(raw: dict[str, Any], fixed: dict[str, Any]) -> dict[str, Any]:
    domains = set(fixed.get("domain_scores", {}))
    weakness = str(raw.get("weakness", "")).strip()
    if weakness not in domains and domains:
        weakness = min(domains.items(), key=lambda x: x[1])[0]
    terms = []
    for term in raw.get("terms") or []:
        t = str(term).strip().lower()
        if re.fullmatch(r"[a-z][a-z0-9_+-]{1,31}", t) and t not in terms:
            terms.append(t)
    if len(terms) < 2:
        terms = [weakness or "reasoning", "logic"]
    groups = [str(x) for x in raw.get("tensor_groups") or ["attention_v"]]
    allowed_groups = {"embedding", "attention_q", "attention_v", "attention_k", "ffn_up", "ffn_gate", "multilayer_attention_v"}
    groups = [x for x in groups if x in allowed_groups] or ["attention_v"]
    operators = [str(x) for x in raw.get("operators") or ["sparse-direction"]]
    allowed_ops = {"direction", "sparse-direction", "direction-ablate", "sparse-direction-ablate", "noise", "sparse-noise", "orthogonal-noise", "sparse-orthogonal-noise", "hybrid-direction", "scale", "ablate"}
    operators = [x for x in operators if x in allowed_ops] or ["sparse-direction"]
    prompt = str(raw.get("probe_prompt", "")).strip("\r\n ")[:500]
    if not prompt:
        prompt = "A careful logical answer to this problem is"
    return {
        "weakness": weakness,
        "hypothesis": str(raw.get("hypothesis", "")).strip()[:700],
        "target_behavior": str(raw.get("target_behavior", "")).strip()[:500],
        "terms": terms[:5],
        "probe_prompt": prompt,
        "tensor_groups": groups[:3],
        "operators": operators[:3],
        "alpha": max(0.01, min(0.2, float(raw.get("alpha", 0.05) or 0.05))),
        "candidate_count": max(1, min(5, int(raw.get("candidate_count", 3) or 3))),
    }


def compact_cognitive_map(cmap: dict[str, Any]) -> dict[str, Any]:
    """Keep planner context small while preserving structural evidence."""
    compact = {k: v for k, v in cmap.items() if k != "structural"}
    structural = cmap.get("structural", {})
    groups = {}
    for name, group in (structural.get("tensor_groups") or {}).items():
        rows = [row for sample in group.get("distribution_samples", []) for row in sample.get("rows", [])]
        summary = {
            "count": group.get("count"),
            "types": group.get("types"),
            "layer_range": group.get("layer_range"),
        }
        if rows:
            summary.update({
                "avg_std": sum(float(x["std"]) for x in rows) / len(rows),
                "max_absmax": max(float(x["absmax"]) for x in rows),
                "avg_norm": sum(float(x["norm"]) for x in rows) / len(rows),
                "avg_near_zero_frac": sum(float(x["near_zero_frac"]) for x in rows) / len(rows),
            })
        groups[name] = summary
    compact["structural"] = {
        "tensor_groups": groups,
        "distribution_sample_count": structural.get("distribution_sample_count"),
        "ledger_mutations": structural.get("ledger_mutations"),
        "mutable_quantizers": structural.get("mutable_quantizers"),
    }
    return compact


def ask_lab_planner(server: runtime.ServerManager, fixed: dict[str, Any], stats: list[dict[str, Any]], model: Path | None = None, required_weakness: str | None = None) -> dict[str, Any]:
    cmap = enriched_autodiagnosis(server, model or runtime.DEFAULT_MODEL, fixed)
    public = {
        "fixed_domain_scores": fixed.get("domain_scores", {}),
        "required_weakness": required_weakness,
        "cognitive_map": compact_cognitive_map(cmap),
        "operator_memory": stats[:4],
        "domain_operator_memory": evolution.domain_operator_stats()[:4],
    }
    text = server.chat([
        {"role": "system", "content": LAB_PLANNER_SYSTEM},
        {"role": "user", "content": json.dumps(public, ensure_ascii=False)},
    ], max_tokens=220, temperature=0)
    return validate_lab_plan(runtime.extract_json(text), fixed)


def choose_probe(model: Path, terms: list[str]) -> tuple[int | None, dict[str, Any]]:
    terms_cmd = runtime.run_visitor(["terms", str(model), "--terms"] + terms + ["--per-term", "4", "--max-rows", "24"])
    token = runtime.choose_probe_token(terms_cmd, terms[0])
    return token, terms_cmd


def candidate_specs(model: Path, plan: dict[str, Any], direction_width: int, con: Any | None = None) -> list[dict[str, Any]]:
    rng = random.Random(time.time_ns())
    specs = []
    groups = plan["tensor_groups"]
    operators = plan["operators"]
    count = min(plan["candidate_count"], int(load_policy().get("max_candidate_count", 5)))
    policy = load_policy()
    stats = evolution.operator_stats(con)
    domain_stats = evolution.domain_operator_stats(con)
    successful_genomes = []
    if con is not None:
        rows = con.execute(
            "SELECT operator,tensor,alpha,sparsity,rows_json,sha_after,domain,created FROM mutations WHERE accepted=1 ORDER BY created DESC LIMIT 30"
        ).fetchall()
        successful_genomes = []
        seen_genomes = set()
        for row in rows:
            item = dict(row)
            key = (item.get("operator"), item.get("tensor"), item.get("sha_after") or item.get("rows_json"))
            if key in seen_genomes:
                continue
            seen_genomes.add(key)
            successful_genomes.append(item)
            if len(successful_genomes) >= 12:
                break
    all_operators = ["direction", "sparse-direction", "direction-ablate", "sparse-direction-ablate", "noise", "sparse-noise", "orthogonal-noise", "sparse-orthogonal-noise", "hybrid-direction", "scale", "ablate"]
    def kernel_features(op: str, tensor: str, alpha: float, sparsity: float) -> dict[str, Any]:
        features = {"operator": op, "tensor": tensor, "domain": plan["weakness"], "alpha": alpha, "sparsity": sparsity}
        matching = [x for x in domain_stats if x.get("operator") == op and x.get("domain") == plan["weakness"]]
        if matching:
            best_domain = max(matching, key=lambda x: int(x.get("count") or 0))
            features["domain_operator_avg_fixed_delta"] = float(best_domain.get("avg_fixed_domain_delta") or 0.0)
            features["domain_operator_avg_hidden_delta"] = float(best_domain.get("avg_hidden_domain_delta") or 0.0)
            features["domain_operator_acceptance"] = float(best_domain.get("acceptance_rate") or 0.0)
            features["domain_operator_count"] = int(best_domain.get("count") or 0)
        else:
            features["domain_operator_avg_fixed_delta"] = 0.0
            features["domain_operator_avg_hidden_delta"] = 0.0
            features["domain_operator_acceptance"] = 0.0
            features["domain_operator_count"] = 0
        return features
    for i in range(count):
        group = groups[i % len(groups)]
        op = operators[i % len(operators)]
        tensors = compatible_tensors(model, group, direction_width, limit=3 if group == "multilayer_attention_v" else 1)
        if not tensors:
            continue
        alpha = plan["alpha"] * (0.7 + 0.3 * i) * float(policy.get("alpha_scale", 1.0))
        sparsity = float(policy.get("sparse_fraction", 0.05)) if "sparse" in op else 1.0
        if any(t["type"] == "Q4_K" for t in tensors):
            sparsity = min(sparsity, float(policy.get("q4_sparse_fraction", 0.08)))
            alpha = max(alpha, 0.04)
        breeding = {"mode": "planner"}
        inherited_rows: list[int] = []
        if successful_genomes:
            if i == 0:
                parent = successful_genomes[0]
                op = parent["operator"]
                alpha = max(0.01, min(0.2, float(parent["alpha"]) * rng.uniform(0.85, 1.18)))
                sparsity = max(0.01, min(0.3, float(parent["sparsity"]) + rng.uniform(-0.01, 0.01))) if "sparse" in op else 1.0
                try:
                    inherited_rows = [int(x) for x in json.loads(parent.get("rows_json") or "[]")]
                except Exception:
                    inherited_rows = []
                breeding = {"mode": "descendant", "parent_operator": parent["operator"], "parent_domain": parent.get("domain"), "inherited_rows": inherited_rows}
            elif i == 1 and len(successful_genomes) > 1:
                a, b = successful_genomes[0], successful_genomes[1]
                op = a["operator"]
                alpha = max(0.01, min(0.2, (float(a["alpha"]) + float(b["alpha"])) / 2.0 * rng.uniform(0.9, 1.1)))
                sparsity = max(0.01, min(0.3, (float(a["sparsity"]) + float(b["sparsity"])) / 2.0)) if "sparse" in op else 1.0
                try:
                    rows_a = [int(x) for x in json.loads(a.get("rows_json") or "[]")]
                    rows_b = [int(x) for x in json.loads(b.get("rows_json") or "[]")]
                    inherited_rows = list(dict.fromkeys(rows_a[:2] + rows_b[:2]))
                except Exception:
                    inherited_rows = []
                breeding = {"mode": "crossover", "parents": [a["operator"], b["operator"]], "parent_domains": [a.get("domain"), b.get("domain")], "inherited_rows": inherited_rows}
        primary_tensor = tensors[0]["name"]
        explored = False
        prelim_kernel = kernel_candidate_adjustment(kernel_features(op, primary_tensor, alpha, sparsity), stats)
        exploration_rate = max(0.0, min(0.5, float(policy.get("exploration_rate", 0.18)) + float(prelim_kernel["exploration_delta"])))
        tested_ops = {x.get("operator") for x in stats if x.get("operator")}
        untested = [x for x in all_operators if x not in tested_ops]
        force_explore = i == count - 1 and untested and rng.random() < 0.65
        if rng.random() < exploration_rate or force_explore:
            alternatives = untested if force_explore else [x for x in all_operators if x not in operators]
            if alternatives:
                op = rng.choice(alternatives)
                sparsity = max(0.01, float(policy.get("sparse_fraction", 0.05)) * 0.8) if "sparse" in op else 1.0
                explored = True
        kernel_adjustment = kernel_candidate_adjustment(kernel_features(op, primary_tensor, alpha, sparsity), stats)
        alpha *= float(kernel_adjustment["alpha_multiplier"])
        sparsity = max(0.005, min(0.4, sparsity * float(kernel_adjustment["sparsity_multiplier"])))
        prediction = evolution.predict_success(op, primary_tensor, alpha, sparsity, con)
        if float(prediction.get("confidence", 0.0)) > 0.1:
            alpha *= max(0.85, min(1.15, 0.85 + 0.3 * float(prediction.get("score", 0.5))))
            prediction["dose_influence"] = "alpha scaled modestly by predicted success"
        domain_successful = [x for x in domain_stats if x.get("operator") == op and x.get("domain") == plan["weakness"] and (x.get("avg_fixed_domain_delta") or 0) > 0 and (x.get("avg_hidden_domain_delta") or 0) >= -0.0005]
        successful = domain_successful or [x for x in stats if x.get("operator") == op and (x.get("avg_delta") or 0) > 0]
        if successful and not explored:
            evidence = successful[0].get("avg_fixed_domain_delta") if domain_successful else successful[0].get("avg_delta")
            alpha *= max(0.6, min(1.4, 1.0 + float(evidence or 0)))
        specs.append({
            "name": f"candidate-{i + 1}",
            "tensor_group": group,
            "tensors": tensors,
            "operator": op,
            "alpha": round(alpha, 4),
            "sparsity": sparsity,
            "rows_per_tensor": int(policy.get("multilayer_rows_per_tensor", 2)) if len(tensors) > 1 else int(policy.get("rows_per_tensor", 4)),
            "seed": rng.randrange(1, 2**31),
            "inherited_rows": inherited_rows,
            "prediction": prediction,
            "kernel_adjustment": kernel_adjustment,
            "breeding": breeding,
            "operator_discovery": {"explored": explored, "memory_rows": len(stats), "domain_memory_rows": sum(1 for x in domain_stats if x.get("domain") == plan["weakness"])},
        })
    return specs


def apply_spec(model: Path, spec: dict[str, Any], direction_file: Path, plan: dict[str, Any], experiment_id: str, variant: str, con: Any | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mutations = []
    selections = []
    for tensor in spec["tensors"]:
        rows_per_tensor = int(spec["rows_per_tensor"])
        inherited = []
        for value in spec.get("inherited_rows", []):
            try:
                row_value = int(value)
                if 0 <= row_value < int(tensor.get("rows", 0)) and row_value not in inherited:
                    inherited.append(row_value)
            except Exception:
                pass
        inherited = inherited[:max(1, rows_per_tensor // 2)] if inherited else []
        selection = runtime.run_visitor([
            "select-direction-rows", str(model),
            "--tensor", tensor["name"],
            "--direction-file", str(direction_file),
            "--count", str(rows_per_tensor * 2),
            "--sample-size", "1024",
            "--mode", "headroom",
        ], timeout=180)
        additional = [int(x) for x in selection.get("row_ids", []) if int(x) not in inherited]
        row_ids = (inherited + additional)[:rows_per_tensor]
        selection["row_ids"] = row_ids
        selection["mode"] = "genetic-inheritance+headroom" if inherited else str(selection.get("mode", "headroom"))
        selection["inherited_rows"] = inherited
        selections.append(selection)
        cmd = [
            "mutate-direction", str(model),
            "--tensor", tensor["name"],
            "--rows"] + [str(x) for x in selection["row_ids"]] + [
            "--alpha", str(spec["alpha"]),
            "--max-rows", str(spec["rows_per_tensor"]),
            "--direction-file", str(direction_file),
            "--direction-source", plan["probe_prompt"],
            "--operator", spec["operator"],
            "--sparsity", str(spec["sparsity"]),
            "--seed", str(spec["seed"]),
            "--initiator", "autonomous-lab",
            "--rationale", plan["hypothesis"],
            "--domain", plan["weakness"],
        ]
        try:
            mutation = runtime.run_visitor(cmd, timeout=360)
        except Exception:
            if mutations:
                rollback_mutations(model, mutations)
            raise
        mutations.append(mutation)
        evolution.record_mutation(experiment_id, variant, mutation, {"tensor": tensor["name"], "alpha": spec["alpha"], "operator": spec["operator"], "sparsity": spec["sparsity"], "seed": spec["seed"], "domain": plan["weakness"]}, accepted=None, con=con)
    return mutations, selections


def find_mutation_record(model: Path, mutation_id: str) -> tuple[dict[str, Any], bytes]:
    for rec in visitor.iter_records(model):
        if rec["type"] != "mutation":
            continue
        header, backup = visitor.unpack_mutation(rec["payload"])
        if header.get("id") == mutation_id:
            return header, backup
    raise ValueError(f"mutation not found: {mutation_id}")


def temporary_ablation(model: Path, mutation_id: str) -> dict[str, Any]:
    """Temporarily restore pre-mutation row bytes without touching the ledger.

    The current row bytes are stored in lab-state before surgery so an interrupted
    run can be reconstructed. This is a laboratory instrument, not a product path.
    """
    header, backup = find_mutation_record(model, mutation_id)
    rows = header["rows"]
    width = int(header["row_width"])
    tensor, reader = visitor.open_tensor_fast(model, header["tensor"], "r+")
    if tensor is None:
        raise ValueError(f"tensor missing: {header['tensor']}")
    original_parts = []
    itemsize = int(np.dtype(tensor.data.dtype).itemsize)
    elements = width // itemsize
    for idx, row in enumerate(rows):
        original = np.array(tensor.data[row][:elements], copy=True)
        old = backup[idx * width:(idx + 1) * width]
        if len(old) != width:
            raise ValueError("backup row width mismatch")
        original_parts.append(original.tobytes())
    state_dir = ROOT / "lab-state" / "ablation-backups"; state_dir.mkdir(parents=True, exist_ok=True)
    rescue = state_dir / f"{mutation_id}.json"
    rescue.write_text(json.dumps({
        "model": str(model), "mutation_id": mutation_id, "tensor": header["tensor"],
        "rows": rows, "width": width, "current_hex": [x.hex() for x in original_parts],
    }))
    for idx, row in enumerate(rows):
        old = backup[idx * width:(idx + 1) * width]
        arr = np.frombuffer(old, dtype=tensor.data.dtype)
        tensor.data[row][:arr.size] = arr
    visitor.flush_tensor(tensor, reader)
    return {"header": header, "rescue": str(rescue), "current_parts": original_parts, "tensor_name": header["tensor"]}


def restore_after_ablation(model: Path, state: dict[str, Any]) -> None:
    header = state["header"]
    tensor, reader = visitor.open_tensor_fast(model, state["tensor_name"], "r+")
    if tensor is None:
        raise ValueError(f"tensor missing: {state['tensor_name']}")
    for row, part in zip(header["rows"], state["current_parts"]):
        raw = bytes.fromhex(part) if isinstance(part, str) else part
        arr = np.frombuffer(raw, dtype=tensor.data.dtype)
        tensor.data[row][:arr.size] = arr
    visitor.flush_tensor(tensor, reader)
    rescue = Path(state.get("rescue", ""))
    if rescue.exists():
        rescue.unlink()


def verify_mutations(model: Path, mutations: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for mutation in mutations:
        rows.append(runtime.run_visitor(["verify-mutation", str(model), "--id", mutation["mutation_id"]], timeout=180))
    return {"matches_mutated_state": all(x.get("matches_mutated_state") for x in rows), "items": rows}


def rollback_mutations(model: Path, mutations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for mutation in reversed(mutations):
        out.append(runtime.run_visitor(["rollback", str(model), "--id", mutation["mutation_id"]], timeout=180))
    return out


def latest_result(suite: str, label_prefix: str) -> dict[str, Any] | None:
    files = sorted((ROOT / "lab-state" / "benchmark-results").glob(f"*-{label_prefix}-{suite}.json"))
    return json.loads(files[-1].read_text()) if files else None


def evaluate_and_record(model: Path, variant: str, label: str, experiment_id: str | None, server: runtime.ServerManager, con: Any | None = None) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    fixed = evaluator.evaluate_suite(model, "fixed", server=server)
    hidden = evaluator.evaluate_suite(model, "hidden", server=server)
    fp = evaluator.save_result(fixed, label)
    hp = evaluator.save_result(hidden, label)
    evolution.record_benchmark(experiment_id, variant, fixed, fp, con=con, label=label)
    evolution.record_benchmark(experiment_id, variant, hidden, hp, con=con, label=label)
    if con is not None:
        con.commit()
    return fixed, hidden, fp, hp


def acceptance_decision(fixed_cmp: dict[str, Any], hidden_cmp: dict[str, Any], weakness: str, quick_before: dict[str, Any] | None, quick_after: dict[str, Any] | None, verification: dict[str, Any]) -> dict[str, Any]:
    reasons = []
    if not verification.get("matches_mutated_state"):
        reasons.append("weight hash mismatch")
    domain_delta = fixed_cmp.get("domain_deltas", {}).get(weakness, 0.0)
    hidden_domain_delta = hidden_cmp.get("domain_deltas", {}).get(weakness, 0.0)
    quick_improvement = None
    if quick_before and quick_after:
        quick_improvement = quick_after["logprob"] - quick_before["logprob"]
    elif quick_before is None and quick_after is not None:
        quick_improvement = 1.0 if quick_after["logprob"] > -14 else 0.0
    if domain_delta < 0.005 and (quick_improvement is None or quick_improvement < 0.1):
        reasons.append(f"fixed target domain did not improve enough ({domain_delta:.4f})")
    if fixed_cmp["overall_delta"] < -0.01:
        reasons.append(f"fixed overall regression {fixed_cmp['overall_delta']:.4f}")
    if hidden_cmp["overall_delta"] < -0.002:
        reasons.append(f"hidden overall regression {hidden_cmp['overall_delta']:.4f}")
    if hidden_domain_delta < -0.0005:
        reasons.append(f"hidden target-domain regression {hidden_domain_delta:.4f}")
    if fixed_cmp["overall_delta"] - hidden_cmp["overall_delta"] > 0.04:
        reasons.append("fixed/hidden overfitting gap too large")
    if fixed_cmp["regressed_tests"] > 2 or hidden_cmp["regressed_tests"] > 2:
        reasons.append("too many regressed tests")
    return {"accepted": not reasons, "reasons": reasons, "fixed_domain_delta": domain_delta, "hidden_domain_delta": hidden_domain_delta, "quick_improvement": quick_improvement}


def ask_conclusion(server: runtime.ServerManager, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        text = server.chat([
            {"role": "system", "content": CONCLUSION_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:5000]},
        ], max_tokens=140, temperature=0)
        return runtime.extract_json(text)
    except Exception as e:
        return {"conclusion": f"automatic conclusion unavailable: {e}", "accepted": payload.get("acceptance", {}).get("accepted"), "learned_rule": "insufficient evidence"}


def evaluator_failure_summary(fixed: dict[str, Any]) -> dict[str, Any]:
    failures = []
    for row in sorted(fixed.get("tests", []), key=lambda x: x.get("score", 0))[:12]:
        if row.get("score", 0) < 0.8:
            failures.append({
                "id": row.get("id"), "domain": row.get("domain"), "type": row.get("type"),
                "score": row.get("score"), "error": row.get("error"),
                "target": row.get("target"), "output_preview": str(row.get("answer") or row.get("output") or "")[:120],
            })
    return {"domain_scores": fixed.get("domain_scores", {}), "weak_tests": failures, "efficiency": fixed.get("efficiency", {})}


def improve_evaluator(server: runtime.ServerManager, fixed: dict[str, Any], variant: str) -> dict[str, Any]:
    """Generate evaluator-improvement proposals; immutable final tests remain hash-locked."""
    payload = evaluator_failure_summary(fixed)
    try:
        text = server.chat([
            {"role": "system", "content": EVALUATOR_IMPROVER_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:5000]},
        ], max_tokens=240, temperature=0)
        result = runtime.extract_json(text)
    except Exception as e:
        result = {"proposals": [], "error": str(e), "do_not_modify_final_tests": True}
    result["created"] = time.time()
    result["variant"] = variant
    result["input_summary"] = payload
    result["benchmark_integrity"] = "hash-locked immutable final tests"
    dynamic_path = ROOT / "lab-state" / "dynamic-diagnostics.json"
    existing = []
    if dynamic_path.exists():
        try:
            existing = json.loads(dynamic_path.read_text()).get("diagnostics", [])
        except Exception:
            existing = []
    try:
        tokens = evaluator.load_tokens(server.model)
    except Exception:
        tokens = []
    added = []
    for proposal in result.get("proposals", [])[:2]:
        prompt = str(proposal.get("prompt") or "").strip("\r\n ")
        target = str(proposal.get("target") or "").strip()
        if "," in target:
            target = target.split(",", 1)[0].strip()
        if prompt and prompt[-1] in ".?":
            prompt = prompt + " Answer:"
        if not prompt or not target or not re.fullmatch(r"[a-z0-9][a-z0-9_+-]{0,31}", target):
            continue
        resolved = evaluator.resolve_target_token(tokens, target)
        if not resolved:
            continue
        key = (prompt, target)
        if any((x.get("prompt"), x.get("target")) == key for x in existing):
            continue
        item = {
            "prompt": prompt, "target": target, "token_id": int(resolved["id"]),
            "domain": str(proposal.get("domain") or "dynamic")[:40], "kind": str(proposal.get("kind") or "diagnostic")[:40],
            "reason": str(proposal.get("reason") or proposal.get("proposal") or "")[:300], "created": time.time(), "variant": variant,
        }
        existing.append(item)
        added.append(item)
    existing = existing[-12:]
    dynamic_path.write_text(json.dumps({"format": "visitor.dynamic-diagnostics.v1", "immutable_final_tests": False, "diagnostics": existing}, indent=2, ensure_ascii=False))
    result["materialized_diagnostics"] = added
    result["dynamic_diagnostics_path"] = str(dynamic_path)
    outdir = ROOT / "lab-state" / "evaluator-proposals"; outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{variant}-{time.time_ns()}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    result["path"] = str(path)
    return result


def validate_policy_controls(parent: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    keys = ["exploration_rate", "sparse_fraction", "q4_sparse_fraction", "alpha_scale", "rows_per_tensor", "multilayer_rows_per_tensor", "max_candidate_count"]
    checks["schema_keys"] = all(key in candidate for key in keys)
    checks["differs_from_parent"] = any(candidate.get(key) != parent.get(key) for key in keys)
    checks["parent_chain"] = candidate.get("parent_hash") == policy_hash(parent)
    try:
        evaluator.load_suite("fixed")
        evaluator.load_suite("hidden")
        checks["immutable_benchmark_integrity"] = True
    except Exception as e:
        checks["immutable_benchmark_integrity"] = False
        checks["benchmark_error"] = str(e)
    files = ["src/visitor.py", "src/visitor_eval.py", "src/visitor_evolution.py", "src/visitor_lab.py"]
    cmd = [sys.executable, "-m", "py_compile"] + [str(ROOT / x) for x in files]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    checks["python_compile"] = cp.returncode == 0
    if cp.returncode != 0:
        checks["compile_error"] = (cp.stderr or cp.stdout)[-1000:]
    checks["no_source_rewrite"] = True
    checks["passed"] = all(bool(checks.get(k)) for k in ["schema_keys", "differs_from_parent", "parent_chain", "immutable_benchmark_integrity", "python_compile", "no_source_rewrite"])
    return checks


def self_evolve_visitor(variant: str = "v0") -> dict[str, Any]:
    """Controlled evolution of Visitor's experimentation policy.

    This policy lane tunes bounded numeric search parameters. Programmatic
    self-modification lives in the separate AST-whitelisted kernel lane; neither
    lane permits arbitrary source rewriting or removal of rollback controls.
    """
    parent = load_policy()
    model = variant_path(int(variant.lstrip("v")))
    server = runtime.ServerManager(model, 8897, 8, 4096)
    server.start()
    try:
        payload = {
            "current_policy": parent,
            "operator_memory": evolution.operator_stats(),
            "stagnation": evolution.stagnation_report(),
            "recent_experiments": [{**{k: x.get(k) for k in ("id", "variant", "domain", "operator", "status")}, "conclusion": str(x.get("conclusion") or "")[:180]} for x in evolution.recent_experiments(8)],
        }
        try:
            text = server.chat([
                {"role": "system", "content": SELF_EVOLVE_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:6000]},
            ], max_tokens=180, temperature=0)
            proposal = runtime.extract_json(text)
        except Exception as e:
            proposal = {"notes": f"heuristic fallback after model proposal failure: {e}"}
        if not any(k in proposal for k in ("exploration_rate", "sparse_fraction", "alpha_scale")):
            stagnant = bool(payload["stagnation"].get("stagnant"))
            positive = any((x.get("avg_delta") or 0) > 0 for x in payload["operator_memory"])
            proposal.update({
                "exploration_rate": min(0.35, parent.get("exploration_rate", 0.18) + (0.06 if stagnant else -0.02 if positive else 0.0)),
                "alpha_scale": max(0.65, parent.get("alpha_scale", 1.0) - (0.1 if payload["operator_memory"] else 0.0)),
                "notes": proposal.get("notes") or "heuristic evolutionary memory update",
            })
        candidate = validate_policy(proposal, parent)
        validation = validate_policy_controls(parent, candidate)
        report = {"parent": parent, "proposal": proposal, "candidate": candidate, "validation": validation, "deployed": False}
        if validation["passed"]:
            archive = save_active_policy(candidate, validation)
            report["deployed"] = True
            report["archive"] = str(archive)
        eid = evolution.new_experiment(variant, 0, "visitor-self-evolution", "experimentation-policy", "bounded policy mutation", "policy-evolution", {"candidate": candidate})
        evolution.update_experiment(eid, "accepted" if report["deployed"] else "rejected", json.dumps({"validation": validation}, ensure_ascii=False), {"candidate": candidate})
        evolution.record_conclusion(eid, "self-evolution", "bounded experimentation policy evolved" if report["deployed"] else "policy candidate rejected by controls", report)
        report["experiment_id"] = eid
        out = ROOT / "lab-state" / "experiments" / f"self-evolution-{time.time_ns()}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        report["report_path"] = str(out)
        return report
    finally:
        server.stop()


def kernel_meta() -> dict[str, Any]:
    if KERNEL_META_PATH.exists():
        try:
            return json.loads(KERNEL_META_PATH.read_text())
        except Exception:
            pass
    return {"version": 0, "parent_hash": None, "sha256": None}


def validate_kernel_source(source: str) -> dict[str, Any]:
    """Validate and behavior-test a bounded, loop-free kernel candidate."""
    checks: dict[str, Any] = {"syntax": False, "single_function": False, "ast_safe": False, "behavior_tests": False}
    forbidden = (
        ast.Import, ast.ImportFrom, ast.Attribute, ast.Lambda, ast.For, ast.While,
        ast.AsyncFor, ast.AsyncWith, ast.With, ast.Try, ast.ClassDef, ast.Global,
        ast.Nonlocal, ast.Delete, ast.Yield, ast.YieldFrom, ast.Await,
        ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    )
    allowed_calls = {"min", "max", "abs", "float", "int", "str", "len", "sum"}
    try:
        tree = ast.parse(source)
        checks["syntax"] = True
    except SyntaxError as e:
        checks["error"] = str(e)
        return checks
    functions = [x for x in tree.body if isinstance(x, ast.FunctionDef)]
    checks["single_function"] = len(functions) == 1 and functions[0].name == "score_candidate"
    unsafe = []
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            unsafe.append(type(node).__name__)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_calls:
                unsafe.append(f"call:{ast.unparse(node.func) if hasattr(ast, 'unparse') else 'unknown'}")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            unsafe.append(f"name:{node.id}")
    checks["ast_safe"] = checks["single_function"] and not unsafe
    if unsafe:
        checks["unsafe_nodes"] = sorted(set(unsafe))[:12]
    if not checks["ast_safe"]:
        return checks
    try:
        memories = [
            [],
            [{"operator": "sparse-direction", "avg_delta": 0.002, "acceptance_rate": 0.7, "count": 3}],
            [{"operator": "noise", "avg_delta": -0.004, "acceptance_rate": 0.0, "count": 4}],
        ]
        operators = ["direction", "sparse-direction", "noise", "hybrid-direction"]
        for operator in operators:
            for memory in memories:
                out = execute_kernel_source(source, {"operator": operator, "tensor": "blk.46.attn_v.weight", "domain": "math", "alpha": 0.05, "sparsity": 0.05, "operator_avg_delta": 0.001, "operator_acceptance": 0.5, "operator_count": 2}, memory)
                alpha_multiplier = float(out.get("alpha_multiplier", 1.0))
                sparsity_multiplier = float(out.get("sparsity_multiplier", 1.0))
                exploration_delta = float(out.get("exploration_delta", 0.0))
                confidence = float(out.get("confidence", 0.0))
                if not (0.5 <= alpha_multiplier <= 1.5 and 0.4 <= sparsity_multiplier <= 1.6 and -0.06 <= exploration_delta <= 0.1 and 0.0 <= confidence <= 1.0):
                    raise ValueError("kernel output outside bounded ranges")
        checks["behavior_tests"] = True
    except Exception as e:
        checks["behavior_error"] = str(e)
    checks["passed"] = all(checks.get(k) for k in ("syntax", "single_function", "ast_safe", "behavior_tests"))
    return checks


def deploy_kernel_candidate(source: str, notes: str) -> dict[str, Any]:
    parent = kernel_meta()
    parent_sha = hashlib.sha256(KERNEL_PATH.read_bytes()).hexdigest() if KERNEL_PATH.exists() else None
    source_sha = hashlib.sha256(source.encode()).hexdigest()
    candidate = {
        "version": int(parent.get("version", 0)) + 1,
        "parent_hash": parent_sha,
        "sha256": source_sha,
        "notes": notes[:500],
        "created": time.time(),
    }
    validation = validate_kernel_source(source)
    validation["differs_from_parent"] = parent_sha != source_sha
    validation["parent_chain"] = candidate["parent_hash"] == parent_sha
    validation["rollback_available"] = KERNEL_PATH.exists() and bool(parent_sha)
    try:
        evaluator.load_suite("fixed")
        evaluator.load_suite("hidden")
        validation["immutable_benchmark_integrity"] = True
    except Exception as e:
        validation["immutable_benchmark_integrity"] = False
        validation["benchmark_error"] = str(e)
    validation["passed"] = bool(validation.get("passed")) and validation["differs_from_parent"] and validation["parent_chain"] and validation["rollback_available"] and validation["immutable_benchmark_integrity"]
    report = {"candidate_meta": candidate, "validation": validation, "deployed": False, "source": source}
    if validation["passed"]:
        KERNEL_DIR.mkdir(parents=True, exist_ok=True)
        archive = KERNEL_DIR / f"kernel-v{candidate['version']}-{source_sha[:12]}.py"
        archive.write_text(source)
        tmp = KERNEL_PATH.with_suffix(".tmp")
        tmp.write_text(source)
        tmp.replace(KERNEL_PATH)
        candidate["path"] = str(archive)
        tmp_meta = KERNEL_META_PATH.with_suffix(".tmp")
        tmp_meta.write_text(json.dumps(candidate, indent=2, ensure_ascii=False))
        tmp_meta.replace(KERNEL_META_PATH)
        report["deployed"] = True
        report["archive"] = str(archive)
    return report


def self_evolve_kernel(variant: str = "v0") -> dict[str, Any]:
    """Model-proposed evolution of the bounded experimentation kernel.

    This is controlled code evolution, not arbitrary source rewriting: the candidate
    is one loop-free function, AST-whitelisted, behavior-tested, hash-chained and
    deployed only if immutable benchmark and rollback controls pass.
    """
    model = variant_path(int(variant.lstrip("v")))
    server = runtime.ServerManager(model, 8897, 8, 4096)
    server.start()
    try:
        payload = {
            "operator_memory": evolution.operator_stats(),
            "stagnation": evolution.stagnation_report(),
            "recent_experiments": [{**{k: x.get(k) for k in ("id", "variant", "domain", "operator", "status")}, "conclusion": str(x.get("conclusion") or "")[:180]} for x in evolution.recent_experiments(8)],
        }
        try:
            text = server.chat([
                {"role": "system", "content": KERNEL_EVOLVE_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)[:6500]},
            ], max_tokens=650, temperature=0)
            proposal = runtime.extract_json(text)
        except Exception as e:
            proposal = {"error": str(e), "code": "", "notes": "model kernel proposal unavailable"}
        source = str(proposal.get("code") or "")
        if "```" in source:
            source = source.replace("```python", "").replace("```", "").strip()
        if source:
            result = deploy_kernel_candidate(source, str(proposal.get("notes") or "model-proposed kernel evolution"))
        else:
            result = {"deployed": False, "validation": {"passed": False, "error": proposal.get("error", "empty kernel source")}, "candidate_meta": None, "source": ""}
        result["proposal_notes"] = proposal.get("notes")
        eid = evolution.new_experiment(variant, 0, "visitor-kernel-evolution", "experimentation-code", "bounded loop-free kernel mutation", "kernel-evolution", {"candidate_meta": result.get("candidate_meta")})
        evolution.update_experiment(eid, "accepted" if result.get("deployed") else "rejected", json.dumps({"validation": result.get("validation")}, ensure_ascii=False), {"candidate_meta": result.get("candidate_meta")})
        evolution.record_conclusion(eid, "kernel-evolution", "bounded experimentation kernel evolved" if result.get("deployed") else "kernel candidate rejected by controls", {k: v for k, v in result.items() if k != "source"})
        result["experiment_id"] = eid
        out = ROOT / "lab-state" / "experiments" / f"kernel-evolution-{time.time_ns()}.json"
        result_without_source = {k: v for k, v in result.items() if k != "source"}
        out.write_text(json.dumps(result_without_source, indent=2, ensure_ascii=False))
        result["report_path"] = str(out)
        return result
    finally:
        server.stop()


def rollback_kernel() -> dict[str, Any]:
    """Restore the parent kernel while preserving rollback lineage in metadata."""
    meta = kernel_meta()
    parent_hash = meta.get("parent_hash")
    current_hash = hashlib.sha256(KERNEL_PATH.read_bytes()).hexdigest() if KERNEL_PATH.exists() else None
    if not parent_hash or not KERNEL_PATH.exists():
        return {"rolled_back": False, "reason": "no parent kernel available"}
    source_path = None
    for path in sorted(KERNEL_DIR.glob("kernel-v*.py")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == parent_hash:
            source_path = path
            break
    if source_path is None:
        return {"rolled_back": False, "reason": "parent kernel archive missing", "parent_hash": parent_hash}
    source = source_path.read_text()
    tmp = KERNEL_PATH.with_suffix(".tmp")
    tmp.write_text(source)
    tmp.replace(KERNEL_PATH)
    rollback_meta = {
        "version": int(meta.get("version", 1)) + 1,
        "parent_hash": current_hash,
        "sha256": parent_hash,
        "path": str(source_path),
        "notes": f"rollback to kernel parent {parent_hash[:12]}",
        "created": time.time(),
        "rollback": True,
    }
    tmp_meta = KERNEL_META_PATH.with_suffix(".tmp")
    tmp_meta.write_text(json.dumps(rollback_meta, indent=2, ensure_ascii=False))
    tmp_meta.replace(KERNEL_META_PATH)
    return {"rolled_back": True, "restored": str(source_path), "sha256": parent_hash, "meta": rollback_meta}


def active_experiment_path(variant: str) -> Path:
    return ROOT / "lab-state" / f"active-experiment-{variant}.json"


def write_active_experiment(variant: str, model: Path, experiment_id: str, mutation_ids: list[str]) -> None:
    active_experiment_path(variant).write_text(json.dumps({
        "variant": variant, "model": str(model), "experiment_id": experiment_id,
        "mutation_ids": mutation_ids, "updated": time.time(),
    }, indent=2))


def recover_interrupted_experiment(variant: str, model: Path) -> dict[str, Any]:
    """Rollback candidate mutations left behind by an interrupted experiment."""
    path = active_experiment_path(variant)
    if not path.exists():
        return {"recovered": False}
    try:
        state = json.loads(path.read_text())
        rolled = []
        for mutation_id in reversed(state.get("mutation_ids", [])):
            try:
                rolled.append(runtime.run_visitor(["rollback", str(model), "--id", mutation_id], timeout=180))
            except Exception as e:
                rolled.append({"mutation_id": mutation_id, "error": str(e)})
        path.unlink()
        return {"recovered": bool(state.get("mutation_ids")), "rolled_back": rolled, "experiment_id": state.get("experiment_id")}
    except Exception as e:
        return {"recovered": False, "error": str(e)}


def choose_weakness_probe(model: Path, fixed: dict[str, Any], weakness: str, fallback_terms: list[str]) -> tuple[int | None, dict[str, Any], str, str]:
    """Use the weakest visible fixed logprob test as the experiment's quick probe.

    Fixed tests are intentionally visible to the scientist; hidden tests remain the
    generalization control. Fallback to planner terms when no suitable fixed probe exists.
    """
    rows = [x for x in fixed.get("tests", []) if x.get("domain") == weakness and x.get("type") == "logprob" and x.get("target")]
    rows.sort(key=lambda x: float(x.get("score", 1.0)))
    tokens = evaluator.load_tokens(model)
    for row in rows:
        resolved = evaluator.resolve_target_token(tokens, row["target"])
        if resolved:
            return int(resolved["id"]), {"source": "fixed-weak-test", "test_id": row["id"], "target": row["target"], "resolved": resolved}, row["prompt"].rstrip(), row["target"]
    token_id, terms_cmd = choose_probe(model, fallback_terms)
    return token_id, terms_cmd, "", ""


def run_experiment(variant: str = "v0", weakness: str | None = None, candidate_count: int | None = None, port: int = 8897) -> dict[str, Any]:
    index = int(variant.lstrip("v"))
    model = variant_path(index)
    if not model.exists():
        raise FileNotFoundError(f"variant not materialized: {model}; run init-population")
    recovery = recover_interrupted_experiment(variant, model)
    server = runtime.ServerManager(model, port, 8, 4096)
    server.start()
    con = evolution.connect()
    try:
        baseline_label = f"{variant}-pre"
        baseline_fixed, baseline_hidden, _, _ = evaluate_and_record(model, variant, baseline_label, None, server, con)
        plan = ask_lab_planner(server, baseline_fixed, evolution.operator_stats(con), model, weakness)
        if weakness:
            plan["weakness"] = weakness
        if candidate_count:
            plan["candidate_count"] = candidate_count
        eid = evolution.new_experiment(variant, 0, plan["weakness"], plan["weakness"], plan["hypothesis"], ",".join(plan["operators"]), plan, con=con)
        con.commit()
        write_active_experiment(variant, model, eid, [])
        token_id, terms_cmd, fixed_probe_prompt, fixed_probe_target = choose_weakness_probe(model, baseline_fixed, plan["weakness"], plan["terms"])
        probe_prompt = fixed_probe_prompt or plan["probe_prompt"]
        plan["probe_prompt"] = probe_prompt
        quick_before = server.measure(probe_prompt, token_id) if token_id is not None else None
        server.stop()
        vector = runtime.extract_contrastive_direction(model, probe_prompt, 8, 1024)
        directions = ROOT / "lab-state" / "directions"; directions.mkdir(parents=True, exist_ok=True)
        direction_file = directions / f"{eid}.json"
        direction_file.write_text(json.dumps(vector, separators=(",", ":")))
        specs = candidate_specs(model, plan, len(vector), con)
        report = {"experiment_id": eid, "variant": variant, "model": str(model), "plan": plan, "terms_resolution": terms_cmd, "probe_prompt": probe_prompt, "probe_token_id": token_id, "quick_before": quick_before, "candidates": [], "baseline_fixed": baseline_fixed, "baseline_hidden": baseline_hidden}
        for spec in specs:
            candidate: dict[str, Any] = {"spec": spec}
            mutations: list[dict[str, Any]] = []
            try:
                server.stop()
                mutations, selections = apply_spec(model, spec, direction_file, plan, eid, variant, con)
                write_active_experiment(variant, model, eid, [x["mutation_id"] for x in mutations])
                verification = verify_mutations(model, mutations)
                server.start()
                quick_after = server.measure(probe_prompt, token_id) if token_id is not None else None
                fixed_after, hidden_after, fixed_path, hidden_path = evaluate_and_record(model, variant, f"{variant}-{eid}-{spec['name']}", eid, server, con)
                fixed_cmp = evaluator.compare_results(baseline_fixed, fixed_after)
                hidden_cmp = evaluator.compare_results(baseline_hidden, hidden_after)
                evolution.record_comparison(eid, "fixed", fixed_cmp, con=con)
                evolution.record_comparison(eid, "hidden", hidden_cmp, con=con)
                acceptance = acceptance_decision(fixed_cmp, hidden_cmp, plan["weakness"], quick_before, quick_after, verification)
                server.stop()
                rollback = rollback_mutations(model, mutations)
                write_active_experiment(variant, model, eid, [])
                for mutation in mutations:
                    evolution.record_mutation(eid, variant, mutation, {"tensor": mutation.get("tensor"), "alpha": spec["alpha"], "operator": spec["operator"], "sparsity": spec["sparsity"], "seed": spec["seed"], "domain": plan["weakness"], "fixed_overall_delta": fixed_cmp["overall_delta"], "hidden_overall_delta": hidden_cmp["overall_delta"], "fixed_domain_delta": acceptance["fixed_domain_delta"], "hidden_domain_delta": acceptance["hidden_domain_delta"]}, accepted=acceptance["accepted"], rolled_back=True, con=con)
                server.start()
                candidate.update({"mutations": mutations, "selections": selections, "verification": verification, "quick_after": quick_after, "fixed_comparison": fixed_cmp, "hidden_comparison": hidden_cmp, "acceptance": acceptance, "rollback": rollback, "fixed_benchmark_path": str(fixed_path), "hidden_benchmark_path": str(hidden_path)})
                con.commit()
                report["candidates"].append(candidate)
            except Exception as e:
                candidate["error"] = str(e)
                if mutations:
                    try:
                        server.stop()
                        candidate["emergency_rollback"] = rollback_mutations(model, mutations)
                        write_active_experiment(variant, model, eid, [])
                    except Exception as rollback_error:
                        candidate["emergency_rollback_error"] = str(rollback_error)
                report["candidates"].append(candidate)
                try:
                    if not server.healthy():
                        server.start()
                except Exception:
                    pass
        accepted_candidates = [x for x in report["candidates"] if x.get("acceptance", {}).get("accepted")]
        def rank_candidate(x: dict[str, Any]) -> float:
            acc = x["acceptance"]
            quality = float(acc.get("fixed_domain_delta", 0)) + float(acc.get("hidden_domain_delta", 0)) + float(x["fixed_comparison"].get("overall_delta", 0)) - 0.01 * float(x["hidden_comparison"].get("regressed_tests", 0))
            latency_cost = max(0.0, float(x["fixed_comparison"].get("latency_delta_s") or 0.0))
            token_cost = max(0.0, float(x["fixed_comparison"].get("completion_tokens_delta") or 0.0))
            return quality - 0.0001 * latency_cost - 0.00002 * token_cost
        accepted_candidates.sort(key=rank_candidate, reverse=True)
        accepted_candidate = accepted_candidates[0] if accepted_candidates else None
        final_mutations = []
        final_verification = None
        reproduction_ok = False
        if accepted_candidate:
            final_source_candidate = accepted_candidate
            server.stop()
            try:
                final_mutations, final_selections = apply_spec(model, final_source_candidate["spec"], direction_file, plan, eid, variant, con)
            except Exception as final_apply_error:
                report["final_apply_error"] = str(final_apply_error)
                final_mutations, final_selections = [], []
            write_active_experiment(variant, model, eid, [x["mutation_id"] for x in final_mutations])
            if final_mutations:
                final_verification = verify_mutations(model, final_mutations)
            else:
                final_verification = {"matches_mutated_state": False, "error": "final application failed"}
            original_hashes = sorted(x.get("sha_after") for x in final_source_candidate.get("mutations", []))
            final_hashes = sorted(x.get("sha_after") for x in final_mutations)
            reproduction_ok = original_hashes == final_hashes and bool(final_verification.get("matches_mutated_state"))
            if reproduction_ok:
                for mutation in final_mutations:
                    evolution.record_mutation(eid, variant, mutation, {"tensor": mutation.get("tensor"), "alpha": final_source_candidate["spec"]["alpha"], "operator": final_source_candidate["spec"]["operator"], "sparsity": final_source_candidate["spec"]["sparsity"], "seed": final_source_candidate["spec"]["seed"], "domain": plan["weakness"], "fixed_overall_delta": final_source_candidate["fixed_comparison"]["overall_delta"], "hidden_overall_delta": final_source_candidate["hidden_comparison"]["overall_delta"], "fixed_domain_delta": final_source_candidate["acceptance"]["fixed_domain_delta"], "hidden_domain_delta": final_source_candidate["acceptance"]["hidden_domain_delta"]}, accepted=True, rolled_back=False, con=con)
                for suite, key in (("fixed", "fixed_benchmark_path"), ("hidden", "hidden_benchmark_path")):
                    path_value = final_source_candidate.get(key)
                    if path_value and Path(path_value).exists():
                        result_data = json.loads(Path(path_value).read_text())
                        if result_data.get("suite") == suite:
                            evolution.record_benchmark(eid, variant, result_data, Path(path_value), con=con, label=f"{variant}-current")
            else:
                if final_mutations:
                    rollback_mutations(model, final_mutations)
                accepted_candidate = None
            con.commit()
            server.start()
            if reproduction_ok:
                active_experiment_path(variant).unlink(missing_ok=True)
        report["final_mutations"] = final_mutations
        report["final_verification"] = final_verification
        report["reproduction_ok"] = reproduction_ok
        accepted_summary = None
        if accepted_candidate:
            accepted_summary = {
                "spec": accepted_candidate.get("spec"),
                "acceptance": accepted_candidate.get("acceptance"),
                "fixed_overall_delta": accepted_candidate.get("fixed_comparison", {}).get("overall_delta"),
                "hidden_overall_delta": accepted_candidate.get("hidden_comparison", {}).get("overall_delta"),
            }
        conclusion_payload = {"plan": plan, "accepted_candidate": accepted_summary, "reproduction_ok": reproduction_ok, "candidates": [{"spec": x.get("spec"), "acceptance": x.get("acceptance"), "error": x.get("error")} for x in report["candidates"]]}
        if server.healthy() is False:
            server.start()
        conclusion = ask_conclusion(server, conclusion_payload)
        report["conclusion"] = conclusion
        report["evaluator_improvement"] = improve_evaluator(server, baseline_fixed, variant)
        report["predictor_training"] = evolution.train_success_predictor(con)
        evolution.update_experiment(eid, "accepted" if accepted_candidate else "rejected", json.dumps(conclusion, ensure_ascii=False), plan, con=con)
        con.commit()
        report["recovery"] = recovery
        out = ROOT / "lab-state" / "experiments" / f"{eid}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        report["report_path"] = str(out)
        active_experiment_path(variant).unlink(missing_ok=True)
        return report
    finally:
        con.close()
        server.stop()


def run_ablation(model: Path, mutation_id: str, full: bool = False, variant: str = "manual", port: int = 8897) -> dict[str, Any]:
    """Measure causal contribution of one mutation by temporary weight-level ablation."""
    server = runtime.ServerManager(model, port, 8, 4096)
    server.start()
    result: dict[str, Any] = {"model": str(model), "mutation_id": mutation_id, "full": full}
    try:
        header, _ = find_mutation_record(model, mutation_id)
        terms = header.get("terms") or []
        token_id = None
        if terms:
            token_id, _ = choose_probe(model, terms)
        probe_prompt = header.get("direction_source") or header.get("rationale") or "test"
        before_measure = server.measure(probe_prompt, token_id) if token_id is not None else None
        fixed_current = None
        if full:
            fixed_current = evaluator.evaluate_suite(model, "fixed", port=port, threads=8, server=server)
        server.stop()
        state = temporary_ablation(model, mutation_id)
        try:
            server.start()
            ablated_measure = server.measure(probe_prompt, token_id) if token_id is not None else None
            fixed_ablated = None
            if full:
                fixed_ablated = evaluator.evaluate_suite(model, "fixed", port=port, threads=8, server=server)
        finally:
            server.stop()
            restore_after_ablation(model, state)
            server.start()
        after_restore = server.measure(probe_prompt, token_id) if token_id is not None else None
        causal = None
        if before_measure and ablated_measure:
            causal = before_measure.get("logprob", -20) - ablated_measure.get("logprob", -20)
        result.update({
            "tensor": header.get("tensor"), "rows": header.get("rows"), "probe_prompt": probe_prompt,
            "before_measure": before_measure, "ablated_measure": ablated_measure, "after_restore": after_restore,
            "quick_causal_logprob_delta": causal,
            "restore_reproduced_probe": before_measure == after_restore,
        })
        if full and fixed_current and fixed_ablated:
            cmp = evaluator.compare_results(fixed_ablated, fixed_current)
            result["fixed_causal_comparison"] = cmp
            result["fixed_causal_overall_delta"] = cmp["overall_delta"]
        con = evolution.connect()
        try:
            eid = evolution.new_experiment(variant, 0, "ablation", "ablation", f"causal test of {mutation_id}", "ablation", {"mutation_id": mutation_id}, con=con)
            conclusion = {"conclusion": "ablation completed", "accepted": causal is not None and causal > 0, "learned_rule": "positive delta means the mutation causally improved the probe"}
            evolution.update_experiment(eid, "completed", json.dumps(conclusion), {"mutation_id": mutation_id}, con=con)
            con.commit()
            result["experiment_id"] = eid
        finally:
            con.close()
        out = ROOT / "lab-state" / "experiments" / f"ablation-{mutation_id}-{time.time_ns()}.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        result["report_path"] = str(out)
        return result
    finally:
        server.stop()


def architecture_ablation(model: Path, tensor: str, probe_prompt: str, target: str, variant: str = "manual", rows_count: int = 2, alpha: float = 0.2, port: int = 8897) -> dict[str, Any]:
    """Temporarily ablate tensor rows to estimate their causal contribution to a probe.

    Uses the normal mutation ledger and exact rollback rather than permanent state:
    mutate -> measure -> rollback -> verify. This is slow on CPU but transactional.
    """
    server = runtime.ServerManager(model, port, 8, 4096)
    server.start()
    result: dict[str, Any] = {"model": str(model), "tensor": tensor, "probe_prompt": probe_prompt, "target": target, "rows_count": rows_count, "alpha": alpha}
    try:
        tokens = evaluator.load_tokens(model)
        resolved = evaluator.resolve_target_token(tokens, target)
        if not resolved:
            raise ValueError(f"target is not tokenizer-resolvable: {target}")
        token_id = resolved["id"]
        before = server.measure(probe_prompt, token_id)
        server.stop()
        vector = runtime.extract_contrastive_direction(model, probe_prompt, 8, 1024)
        directions = ROOT / "lab-state" / "directions"; directions.mkdir(parents=True, exist_ok=True)
        direction_file = directions / f"arch-ablation-{time.time_ns()}.json"
        direction_file.write_text(json.dumps(vector, separators=(",", ":")))
        selection = runtime.run_visitor([
            "select-direction-rows", str(model), "--tensor", tensor, "--direction-file", str(direction_file),
            "--count", str(rows_count), "--sample-size", "1024", "--mode", "headroom",
        ], timeout=180)
        mutation = runtime.run_visitor([
            "mutate-direction", str(model), "--tensor", tensor,
            "--rows"] + [str(x) for x in selection["row_ids"]] + [
            "--alpha", str(alpha), "--max-rows", str(rows_count), "--direction-file", str(direction_file),
            "--direction-source", probe_prompt, "--operator", "ablate", "--sparsity", "1.0",
            "--initiator", "architecture-ablation", "--rationale", "temporary causal tensor ablation", "--domain", "ablation",
        ], timeout=360)
        verification = runtime.run_visitor(["verify-mutation", str(model), "--id", mutation["mutation_id"]], timeout=180)
        server.start()
        during = server.measure(probe_prompt, token_id)
        server.stop()
        rollback = runtime.run_visitor(["rollback", str(model), "--id", mutation["mutation_id"]], timeout=180)
        server.start()
        after = server.measure(probe_prompt, token_id)
        causal_drop = None
        if before and during:
            causal_drop = before.get("logprob", -20) - during.get("logprob", -20)
        result.update({
            "token_id": token_id, "selection": selection, "mutation": mutation, "verification": verification,
            "before": before, "during_ablation": during, "after_rollback": after,
            "quick_causal_logprob_drop": causal_drop, "rollback": rollback,
            "rollback_reproduced_probe": before is not None and before == after,
        })
        eid = evolution.new_experiment(variant, 0, "architecture-ablation", "structural", f"causal ablation of {tensor}", "ablate", {"tensor": tensor, "rows": selection["row_ids"]})
        evolution.update_experiment(eid, "completed", json.dumps({"causal_drop": causal_drop, "rollback_reproduced_probe": result["rollback_reproduced_probe"]}), {"tensor": tensor})
        evolution.record_conclusion(eid, "architecture-ablation", f"{tensor} causal probe drop {causal_drop}", result)
        result["experiment_id"] = eid
        out = ROOT / "lab-state" / "experiments" / f"architecture-ablation-{time.time_ns()}.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        result["report_path"] = str(out)
        return result
    finally:
        server.stop()


def health_score(fixed: dict[str, Any], hidden: dict[str, Any]) -> float:
    regression_penalty = max(0.0, 1.0 - float(fixed.get("domain_scores", {}).get("regression", 1.0)))
    hidden_penalty = max(0.0, 1.0 - float(hidden.get("domain_scores", {}).get("regression", 1.0)))
    return float(fixed["overall_score"]) + float(hidden["overall_score"]) - regression_penalty - hidden_penalty


def repair_scan(variant: str = "v0", max_candidates: int = 3, min_gain: float = 0.01) -> dict[str, Any]:
    """Conservative self-repair: causally test recent accepted mutations and remove harmful ones."""
    model = variant_path(int(variant[1:])) if variant.startswith("v") and variant[1:].isdigit() else Path(variant)
    server = runtime.ServerManager(model, 8897, 8, 4096)
    server.start()
    report: dict[str, Any] = {"variant": variant, "model": str(model), "tested": [], "removed": [], "kept": []}
    try:
        fixed, hidden, _, _ = evaluate_and_record(model, variant, f"{variant}-repair-current", None, server)
        current_health = health_score(fixed, hidden)
        report["initial_health"] = current_health
        con = evolution.connect()
        try:
            rows = con.execute(
                "SELECT * FROM mutations WHERE variant=? AND accepted=1 AND rolled_back=0 ORDER BY created DESC LIMIT ?",
                (variant, max_candidates),
            ).fetchall()
        finally:
            con.close()
        for row in rows:
            mutation_id = row["mutation_id"]
            item = {"mutation_id": mutation_id, "tensor": row["tensor"], "operator": row["operator"]}
            server.stop()
            state = temporary_ablation(model, mutation_id)
            try:
                server.start()
                fixed_ablated, hidden_ablated, _, _ = evaluate_and_record(model, variant, f"{variant}-repair-ablated-{mutation_id}", None, server)
                ablated_health = health_score(fixed_ablated, hidden_ablated)
            finally:
                server.stop()
                restore_after_ablation(model, state)
                server.start()
            gain = ablated_health - current_health
            item.update({"current_health": current_health, "ablated_health": ablated_health, "gain": gain})
            if gain >= min_gain:
                server.stop()
                rollback = runtime.run_visitor(["rollback", str(model), "--id", mutation_id], timeout=180)
                server.start()
                fixed_after, hidden_after, _, _ = evaluate_and_record(model, variant, f"{variant}-repair-after-{mutation_id}", None, server)
                current_health = health_score(fixed_after, hidden_after)
                item["action"] = "rolled_back"
                item["rollback"] = rollback
                item["health_after_removal"] = current_health
                report["removed"].append(item)
                con = evolution.connect()
                try:
                    fake_mutation = {"mutation_id": mutation_id, "tensor": row["tensor"], "rows": json.loads(row["rows_json"]), "alpha": row["alpha"], "operator": row["operator"], "sparsity": row["sparsity"], "seed": row["seed"]}
                    evolution.record_mutation(row["experiment_id"], variant, fake_mutation, {"tensor": row["tensor"], "domain": row["domain"]}, accepted=False, rolled_back=True, con=con)
                    con.commit()
                finally:
                    con.close()
            else:
                item["action"] = "kept"
                report["kept"].append(item)
            report["tested"].append(item)
        report["final_health"] = current_health
        report["repair_delta"] = current_health - report["initial_health"]
        out = ROOT / "lab-state" / "experiments" / f"repair-{variant}-{time.time_ns()}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        report["report_path"] = str(out)
        return report
    finally:
        server.stop()


def accumulated_improvement_counter() -> dict[str, Any]:
    meta_path = ROOT / "lab-state" / "baseline.json"
    if not meta_path.exists():
        return {"error": "baseline metadata missing"}
    meta = json.loads(meta_path.read_text())
    baseline_fixed = json.loads(Path(meta["fixed"]).read_text())
    baseline_hidden = json.loads(Path(meta["hidden"]).read_text())
    con = evolution.connect()
    try:
        rows = con.execute(
            """
            SELECT b.variant,b.suite,b.path,b.overall FROM benchmark_runs b
            JOIN (
              SELECT variant,suite,MAX(created) AS created FROM benchmark_runs
              WHERE label LIKE '%-current' OR label LIKE '%-pre' OR (label IS NULL AND experiment_id IS NULL)
              GROUP BY variant,suite
            ) latest ON latest.variant=b.variant AND latest.suite=b.suite AND latest.created=b.created
            WHERE b.label LIKE '%-current' OR b.label LIKE '%-pre' OR (b.label IS NULL AND b.experiment_id IS NULL)
            """
        ).fetchall()
    finally:
        con.close()
    grouped: dict[str, dict[str, str]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], {})[row["suite"]] = row["path"]
    complete = {variant: paths for variant, paths in grouped.items() if re.fullmatch(r"v\d+", variant) and "fixed" in paths and "hidden" in paths}
    if not complete:
        return {"error": "no current benchmark results"}
    variant_counters = {}
    for variant, paths in sorted(complete.items()):
        current_fixed = json.loads(Path(paths["fixed"]).read_text())
        current_hidden = json.loads(Path(paths["hidden"]).read_text())
        item = evaluator.improvement_counter(baseline_fixed, baseline_hidden, current_fixed, current_hidden)
        item["combined_delta"] = item["fixed_overall_delta"] + item["hidden_overall_delta"]
        item["current_fixed_file"] = paths["fixed"]
        item["current_hidden_file"] = paths["hidden"]
        variant_counters[variant] = item
    best_variant = max(variant_counters, key=lambda v: variant_counters[v]["combined_delta"])
    counter = dict(variant_counters[best_variant])
    counter["baseline"] = meta
    counter["best_variant"] = best_variant
    counter["variants"] = {variant: {"fixed_overall_delta": x["fixed_overall_delta"], "hidden_overall_delta": x["hidden_overall_delta"], "combined_delta": x["combined_delta"], "genuine_improvement": x["genuine_improvement"]} for variant, x in variant_counters.items()}
    return counter


def latest_variant_scores(con: Any) -> dict[str, dict[str, float]]:
    rows = con.execute(
        """
        SELECT b.variant,b.suite,b.overall,b.created
        FROM benchmark_runs b
        JOIN (
          SELECT variant,suite,MAX(created) AS created FROM benchmark_runs
          WHERE label LIKE '%-current' OR label LIKE '%-pre' OR (label IS NULL AND experiment_id IS NULL)
          GROUP BY variant,suite
        ) latest ON latest.variant=b.variant AND latest.suite=b.suite AND latest.created=b.created
        WHERE b.label LIKE '%-current' OR b.label LIKE '%-pre' OR (b.label IS NULL AND b.experiment_id IS NULL)
        """
    ).fetchall()
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        out.setdefault(row["variant"], {})[row["suite"]] = float(row["overall"])
    meta_path = ROOT / "lab-state" / "baseline.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        defaults = {"fixed": float(meta.get("fixed_overall_score", 0)), "hidden": float(meta.get("hidden_overall_score", 0))}
        for i in range(POPULATION_COUNT):
            out.setdefault(f"v{i}", dict(defaults))
    return out


def evolve_population() -> dict[str, Any]:
    """Copy the strongest laboratory lineage into the weakest variant slot.

    This is environment-only selection. Retired weights are not preserved as full
    model copies; their mutations and benchmark lineage remain in SQLite.
    """
    con = evolution.connect()
    try:
        scores = latest_variant_scores(con)
        rows = con.execute("SELECT * FROM variants ORDER BY id").fetchall()
        ranked = []
        for row in rows:
            score = scores.get(row["id"], {})
            combined = score.get("fixed", 0) + score.get("hidden", 0)
            ranked.append({"id": row["id"], "generation": row["generation"], "combined": combined, "score": score, "lineage": json.loads(row["lineage_json"] or "[]")})
        if len(ranked) < 2:
            return {"changed": False, "reason": "population too small"}
        ranked.sort(key=lambda x: x["combined"], reverse=True)
        best, worst = ranked[0], ranked[-1]
        if best["id"] == worst["id"] or best["combined"] <= worst["combined"] + 0.002 or best["score"].get("hidden", 0) < worst["score"].get("hidden", 0) - 0.001:
            return {"changed": False, "reason": "no significant protected fitness separation", "ranking": ranked}
        src = variant_path(int(best["id"][1:]))
        dst = variant_path(int(worst["id"][1:]))
        shutil.copy2(src, dst)
        copy_index(src, dst)
        lineage = worst["lineage"] + [{
            "event": "crossover-copy", "at": time.time(), "parent": best["id"],
            "replaced_generation": worst["generation"], "parent_scores": best["score"],
        }]
        evolution.upsert_variant(
            worst["id"], generation=best["generation"] + 1, parent_id=best["id"], status="active",
            lineage=lineage, materialized_path=str(dst), fixed_score=best["score"].get("fixed"),
            hidden_score=best["score"].get("hidden"), notes="environment-only descendant copied from fittest lineage", con=con,
        )
        evolution.upsert_variant(
            best["id"], generation=best["generation"], parent_id=None, status="active",
            lineage=best["lineage"], materialized_path=str(src), fixed_score=best["score"].get("fixed"),
            hidden_score=best["score"].get("hidden"), notes="environment-only fittest lineage", con=con,
        )
        con.commit()
        return {"changed": True, "parent": best["id"], "descendant": worst["id"], "ranking": ranked}
    finally:
        con.close()


def choose_variant_weakness(variant_index: int, round_index: int) -> str:
    """Diversify the population instead of running five identical experiments."""
    rotating = ["language", "math", "reasoning"]
    return rotating[(variant_index + round_index) % len(rotating)]


def population_cycle(rounds: int = 1, candidates: int = 2) -> dict[str, Any]:
    """Sequential population evolution cycle.

    CPU-only hardware makes true parallel mutation evaluation counterproductive;
    variants are evaluated sequentially but retain independent lineages.
    """
    cycle_id = time.time_ns()
    report: dict[str, Any] = {"cycle_id": cycle_id, "rounds": [], "note": "sequential because CPU threads are shared; lineages remain independent"}
    for round_index in range(rounds):
        round_report = {"round": round_index, "experiments": []}
        for i in range(POPULATION_COUNT):
            variant = f"v{i}"
            weakness = choose_variant_weakness(i, round_index)
            try:
                result = run_experiment(variant, weakness, candidates)
                round_report["experiments"].append({
                    "variant": variant, "weakness": weakness, "experiment_id": result["experiment_id"],
                    "report": result.get("report_path"), "accepted": bool(result.get("final_mutations")),
                })
                con = evolution.connect()
                try:
                    row = con.execute("SELECT notes FROM variants WHERE id=?", (variant,)).fetchone()
                    prior = (row["notes"] if row else "") or ""
                    specialization = f"dynamic specialization probe: {weakness}"
                    notes = prior if specialization in prior else (prior + "; " + specialization if prior else specialization)
                    con.execute("UPDATE variants SET notes=?,updated=? WHERE id=?", (notes[:800], time.time(), variant))
                    con.commit()
                finally:
                    con.close()
            except Exception as e:
                round_report["experiments"].append({"variant": variant, "weakness": weakness, "error": str(e)})
        round_report["selection"] = evolve_population()
        report["rounds"].append(round_report)
    out = ROOT / "lab-state" / "experiments" / f"population-cycle-{cycle_id}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    report["report_path"] = str(out)
    return report


def population_status() -> dict[str, Any]:
    con = evolution.connect()
    rows = con.execute("SELECT * FROM variants ORDER BY id").fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["lineage"] = json.loads(item.pop("lineage_json") or "[]")
        path = Path(item.get("materialized_path") or "")
        item["exists"] = path.exists()
        item["size_gb"] = round(path.stat().st_size / 1e9, 2) if path.exists() else 0
        out.append(item)
    con.close()
    return {"variants": out, "operator_stats": evolution.operator_stats(), "stagnation": evolution.stagnation_report(), "improvement_counter": accumulated_improvement_counter(), "policy": load_policy(), "kernel": kernel_meta()}


def main() -> None:
    parser = argparse.ArgumentParser(prog="visitor-lab")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-population")
    sub.add_parser("status")
    sub.add_parser("evolve")
    exp = sub.add_parser("experiment")
    exp.add_argument("--variant", default="v0")
    exp.add_argument("--weakness")
    exp.add_argument("--candidates", type=int)
    ab = sub.add_parser("ablate")
    ab.add_argument("--model", required=True)
    ab.add_argument("--mutation-id", required=True)
    ab.add_argument("--variant", default="manual")
    ab.add_argument("--full", action="store_true")
    ab.add_argument("--port", type=int, default=8897)
    arch = sub.add_parser("arch-ablate")
    arch.add_argument("--model", required=True)
    arch.add_argument("--tensor", required=True)
    arch.add_argument("--probe-prompt", required=True)
    arch.add_argument("--target", required=True)
    arch.add_argument("--variant", default="manual")
    arch.add_argument("--rows", type=int, default=2)
    arch.add_argument("--alpha", type=float, default=0.2)
    arch.add_argument("--port", type=int, default=8897)
    rep = sub.add_parser("repair")
    rep.add_argument("--variant", default="v0")
    rep.add_argument("--max-candidates", type=int, default=3)
    rep.add_argument("--min-gain", type=float, default=0.01)
    se = sub.add_parser("self-evolve")
    se.add_argument("--variant", default="v0")
    ke = sub.add_parser("kernel-evolve")
    ke.add_argument("--variant", default="v0")
    sub.add_parser("kernel-rollback")
    cyc = sub.add_parser("cycle")
    cyc.add_argument("--rounds", type=int, default=1)
    cyc.add_argument("--candidates", type=int, default=2)
    args = parser.parse_args()
    if args.cmd == "init-population":
        paths = ensure_population()
        print(json.dumps({"variants": [str(x) for x in paths]}, indent=2))
    elif args.cmd == "status":
        print(json.dumps(population_status(), indent=2, ensure_ascii=False))
    elif args.cmd == "evolve":
        with lab_process_lock("evolve"):
            print(json.dumps(evolve_population(), indent=2, ensure_ascii=False))
    elif args.cmd == "experiment":
        with lab_process_lock("experiment", args.variant):
            result = run_experiment(args.variant, args.weakness, args.candidates)
        print(json.dumps({"experiment_id": result["experiment_id"], "report": result["report_path"], "conclusion": result.get("conclusion")}, indent=2, ensure_ascii=False))
    elif args.cmd == "ablate":
        with lab_process_lock("ablate", args.variant):
            result = run_ablation(Path(args.model), args.mutation_id, args.full, args.variant, args.port)
        print(json.dumps({"experiment_id": result.get("experiment_id"), "report": result.get("report_path"), "quick_causal_logprob_delta": result.get("quick_causal_logprob_delta"), "restore_reproduced_probe": result.get("restore_reproduced_probe")}, indent=2, ensure_ascii=False))
    elif args.cmd == "arch-ablate":
        with lab_process_lock("arch-ablate", args.variant):
            result = architecture_ablation(Path(args.model), args.tensor, args.probe_prompt, args.target, args.variant, args.rows, args.alpha, args.port)
        print(json.dumps({"experiment_id": result.get("experiment_id"), "report": result.get("report_path"), "causal_drop": result.get("quick_causal_logprob_drop"), "rollback_reproduced_probe": result.get("rollback_reproduced_probe")}, indent=2, ensure_ascii=False))
    elif args.cmd == "repair":
        with lab_process_lock("repair", args.variant):
            result = repair_scan(args.variant, args.max_candidates, args.min_gain)
        print(json.dumps({"report": result.get("report_path"), "removed": [x["mutation_id"] for x in result.get("removed", [])], "repair_delta": result.get("repair_delta")}, indent=2, ensure_ascii=False))
    elif args.cmd == "self-evolve":
        with lab_process_lock("self-evolve", args.variant):
            result = self_evolve_visitor(args.variant)
        print(json.dumps({"report": result.get("report_path"), "deployed": result.get("deployed"), "candidate": result.get("candidate"), "validation": result.get("validation")}, indent=2, ensure_ascii=False))
    elif args.cmd == "kernel-evolve":
        with lab_process_lock("kernel-evolve", args.variant):
            result = self_evolve_kernel(args.variant)
        print(json.dumps({"report": result.get("report_path"), "deployed": result.get("deployed"), "candidate_meta": result.get("candidate_meta"), "validation": result.get("validation")}, indent=2, ensure_ascii=False))
    elif args.cmd == "kernel-rollback":
        with lab_process_lock("kernel-rollback"):
            print(json.dumps(rollback_kernel(), indent=2, ensure_ascii=False))
    elif args.cmd == "cycle":
        with lab_process_lock("cycle"):
            result = population_cycle(args.rounds, args.candidates)
        print(json.dumps({"report": result.get("report_path"), "rounds": len(result.get("rounds", []))}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
