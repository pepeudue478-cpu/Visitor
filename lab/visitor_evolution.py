#!/usr/bin/env python3
"""Persistent evolutionary memory for Visitor experiments."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "lab-state"
DB_PATH = STATE / "evolution.sqlite"

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  updated REAL NOT NULL,
  variant TEXT NOT NULL,
  generation INTEGER NOT NULL,
  domain TEXT,
  weakness TEXT,
  hypothesis TEXT,
  operator TEXT,
  status TEXT NOT NULL,
  planner_json TEXT,
  conclusion TEXT,
  parent_ids TEXT
);
CREATE TABLE IF NOT EXISTS mutations (
  mutation_id TEXT PRIMARY KEY,
  experiment_id TEXT NOT NULL,
  created REAL NOT NULL,
  variant TEXT NOT NULL,
  tensor TEXT NOT NULL,
  rows_json TEXT NOT NULL,
  alpha REAL NOT NULL,
  operator TEXT NOT NULL,
  sparsity REAL NOT NULL,
  seed INTEGER NOT NULL,
  kind TEXT,
  sha_before TEXT,
  sha_after TEXT,
  accepted INTEGER,
  rolled_back INTEGER DEFAULT 0,
  metrics_json TEXT,
  domain TEXT,
  FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);
CREATE INDEX IF NOT EXISTS idx_mutations_experiment ON mutations(experiment_id);
CREATE INDEX IF NOT EXISTS idx_mutations_operator ON mutations(operator);
CREATE TABLE IF NOT EXISTS benchmark_runs (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  experiment_id TEXT,
  variant TEXT NOT NULL,
  suite TEXT NOT NULL,
  path TEXT NOT NULL,
  overall REAL NOT NULL,
  domains_json TEXT NOT NULL,
  efficiency_json TEXT,
  label TEXT
);
CREATE INDEX IF NOT EXISTS idx_bench_variant_suite ON benchmark_runs(variant, suite);
CREATE TABLE IF NOT EXISTS comparisons (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  experiment_id TEXT NOT NULL,
  suite TEXT NOT NULL,
  overall_delta REAL NOT NULL,
  improved_tests INTEGER NOT NULL,
  regressed_tests INTEGER NOT NULL,
  latency_delta REAL,
  details_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_comparisons_experiment ON comparisons(experiment_id);
CREATE TABLE IF NOT EXISTS variants (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  updated REAL NOT NULL,
  generation INTEGER NOT NULL,
  parent_id TEXT,
  status TEXT NOT NULL,
  lineage_json TEXT NOT NULL,
  materialized_path TEXT,
  fixed_score REAL,
  hidden_score REAL,
  notes TEXT
);
CREATE TABLE IF NOT EXISTS conclusions (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  experiment_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  data_json TEXT
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    columns = {row[1] for row in con.execute("PRAGMA table_info(benchmark_runs)")}
    if "label" not in columns:
        con.execute("ALTER TABLE benchmark_runs ADD COLUMN label TEXT")
        con.commit()
    return con


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def new_experiment(variant: str, generation: int, domain: str | None = None, weakness: str | None = None, hypothesis: str | None = None, operator: str | None = None, planner: dict[str, Any] | None = None, parent_ids: list[str] | None = None, con: sqlite3.Connection | None = None) -> str:
    own = con is None
    con = con or connect()
    eid = uuid.uuid4().hex[:16]
    now = time.time()
    con.execute(
        "INSERT INTO experiments(id,created,updated,variant,generation,domain,weakness,hypothesis,operator,status,planner_json,parent_ids) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (eid, now, now, variant, generation, domain, weakness, hypothesis, operator, "created", dump(planner or {}), dump(parent_ids or [])),
    )
    if own:
        con.commit(); con.close()
    return eid


def update_experiment(eid: str, status: str | None = None, conclusion: str | None = None, planner: dict[str, Any] | None = None, operator: str | None = None, con: sqlite3.Connection | None = None) -> None:
    own = con is None
    con = con or connect()
    row = con.execute("SELECT status,conclusion,planner_json,operator FROM experiments WHERE id=?", (eid,)).fetchone()
    if row:
        con.execute(
            "UPDATE experiments SET updated=?,status=?,conclusion=?,planner_json=?,operator=? WHERE id=?",
            (time.time(), status or row["status"], conclusion if conclusion is not None else row["conclusion"], dump(planner) if planner is not None else row["planner_json"], operator or row["operator"], eid),
        )
    if own:
        con.commit(); con.close()


def record_mutation(experiment_id: str, variant: str, mutation: dict[str, Any], header: dict[str, Any] | None = None, accepted: bool | None = None, rolled_back: bool = False, con: sqlite3.Connection | None = None) -> None:
    own = con is None
    con = con or connect()
    header = header or {}
    mid = mutation.get("mutation_id") or header.get("id")
    con.execute(
        "INSERT OR REPLACE INTO mutations(mutation_id,experiment_id,created,variant,tensor,rows_json,alpha,operator,sparsity,seed,kind,sha_before,sha_after,accepted,rolled_back,metrics_json,domain) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            mid, experiment_id, time.time(), variant,
            mutation.get("tensor") or header.get("tensor") or "", dump(mutation.get("rows") or header.get("rows") or []),
            float(mutation.get("alpha", header.get("alpha", 0)) or 0), mutation.get("operator") or header.get("operator") or "direction",
            float(mutation.get("sparsity", header.get("sparsity", 1.0)) or 1.0), int(mutation.get("seed", header.get("seed", 0)) or 0),
            header.get("kind"), mutation.get("sha_before") or header.get("sha_before"), mutation.get("sha_after") or header.get("sha_after"),
            None if accepted is None else int(accepted), int(rolled_back), dump({"mutation": mutation, "header": header}), header.get("domain"),
        ),
    )
    if own:
        con.commit(); con.close()


def record_benchmark(experiment_id: str | None, variant: str, result: dict[str, Any], path: Path, con: sqlite3.Connection | None = None, label: str | None = None) -> str:
    own = con is None
    con = con or connect()
    bid = uuid.uuid4().hex[:16]
    con.execute(
        "INSERT INTO benchmark_runs(id,created,experiment_id,variant,suite,path,overall,domains_json,efficiency_json,label) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (bid, time.time(), experiment_id, variant, result["suite"], str(path), float(result["overall_score"]), dump(result.get("domain_scores", {})), dump(result.get("efficiency", {})), label),
    )
    if own:
        con.commit(); con.close()
    return bid


def record_comparison(experiment_id: str, suite: str, comparison: dict[str, Any], con: sqlite3.Connection | None = None) -> str:
    own = con is None
    con = con or connect()
    cid = uuid.uuid4().hex[:16]
    con.execute(
        "INSERT INTO comparisons(id,created,experiment_id,suite,overall_delta,improved_tests,regressed_tests,latency_delta,details_json) VALUES(?,?,?,?,?,?,?,?,?)",
        (cid, time.time(), experiment_id, suite, float(comparison["overall_delta"]), int(comparison["improved_tests"]), int(comparison["regressed_tests"]), comparison.get("latency_delta_s"), dump(comparison)),
    )
    if own:
        con.commit(); con.close()
    return cid


def upsert_variant(variant: str, generation: int, parent_id: str | None = None, status: str = "active", lineage: list[dict[str, Any]] | None = None, materialized_path: str | None = None, fixed_score: float | None = None, hidden_score: float | None = None, notes: str | None = None, con: sqlite3.Connection | None = None) -> None:
    own = con is None
    con = con or connect()
    now = time.time()
    con.execute(
        "INSERT INTO variants(id,created,updated,generation,parent_id,status,lineage_json,materialized_path,fixed_score,hidden_score,notes) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,generation=excluded.generation,parent_id=excluded.parent_id,status=excluded.status,lineage_json=excluded.lineage_json,materialized_path=excluded.materialized_path,fixed_score=excluded.fixed_score,hidden_score=excluded.hidden_score,notes=excluded.notes",
        (variant, now, now, generation, parent_id, status, dump(lineage or []), materialized_path, fixed_score, hidden_score, notes),
    )
    if own:
        con.commit(); con.close()


def operator_stats(con: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    """Aggregate candidate-level outcomes stored in mutation metrics."""
    own = con is None
    con = con or connect()
    rows = con.execute("SELECT operator,tensor,accepted,metrics_json FROM mutations WHERE rolled_back=1").fetchall()
    if own:
        con.close()
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["operator"] or "unknown", row["tensor"] or "unknown")
        item = groups.setdefault(key, {"operator": key[0], "tensor": key[1], "count": 0, "accepted_count": 0, "deltas": [], "positive": 0, "nonpositive": 0})
        item["count"] += 1
        if row["accepted"] == 1:
            item["accepted_count"] += 1
        try:
            metrics = json.loads(row["metrics_json"] or "{}")
            header = metrics.get("header") or {}
            delta = header.get("fixed_overall_delta")
            if delta is not None:
                delta = float(delta)
                item["deltas"].append(delta)
                if delta > 0: item["positive"] += 1
                else: item["nonpositive"] += 1
        except Exception:
            pass
    out = []
    for item in groups.values():
        deltas = item.pop("deltas")
        item["acceptance_rate"] = item["accepted_count"] / item["count"] if item["count"] else 0
        item["avg_delta"] = sum(deltas) / len(deltas) if deltas else None
        out.append(item)
    out.sort(key=lambda x: x["count"], reverse=True)
    return out


def domain_operator_stats(con: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    """Aggregate which mutation operators helped or harmed each weakness domain."""
    own = con is None
    con = con or connect()
    rows = con.execute("SELECT operator,tensor,domain,accepted,metrics_json FROM mutations WHERE rolled_back=1").fetchall()
    if own:
        con.close()
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["operator"] or "unknown", row["tensor"] or "unknown", row["domain"] or "unknown")
        item = groups.setdefault(key, {"operator": key[0], "tensor": key[1], "domain": key[2], "count": 0, "accepted_count": 0, "fixed_domain_deltas": [], "hidden_domain_deltas": []})
        item["count"] += 1
        if row["accepted"] == 1:
            item["accepted_count"] += 1
        try:
            header = (json.loads(row["metrics_json"] or "{}").get("header") or {})
            for field, target in (("fixed_domain_delta", "fixed_domain_deltas"), ("hidden_domain_delta", "hidden_domain_deltas")):
                if header.get(field) is not None:
                    item[target].append(float(header[field]))
        except Exception:
            pass
    out = []
    for item in groups.values():
        fixed = item.pop("fixed_domain_deltas")
        hidden = item.pop("hidden_domain_deltas")
        item["acceptance_rate"] = item["accepted_count"] / item["count"] if item["count"] else 0
        item["avg_fixed_domain_delta"] = sum(fixed) / len(fixed) if fixed else None
        item["avg_hidden_domain_delta"] = sum(hidden) / len(hidden) if hidden else None
        out.append(item)
    out.sort(key=lambda x: (x["count"], x["accepted_count"]), reverse=True)
    return out


def stagnation_report(window: int = 5, con: sqlite3.Connection | None = None) -> dict[str, Any]:
    own = con is None
    con = con or connect()
    rows = con.execute(
        """
        SELECT e.domain,e.operator,c.overall_delta,e.created,e.id
        FROM experiments e JOIN comparisons c ON c.experiment_id=e.id AND c.suite='hidden'
        ORDER BY e.created DESC LIMIT 100
        """
    ).fetchall()
    groups: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        key = f"{row['domain'] or 'unknown'}::{row['operator'] or 'unknown'}"
        groups.setdefault(key, []).append(row)
    stagnant = []
    for key, items in groups.items():
        recent = items[:window]
        if len(recent) >= window and all(float(x["overall_delta"]) <= 0 for x in recent):
            stagnant.append({"key": key, "experiments": [x["id"] for x in recent], "deltas": [x["overall_delta"] for x in recent]})
    result = {"window": window, "stagnant": stagnant, "groups": {k: [x["overall_delta"] for x in v[:window]] for k, v in groups.items()}}
    if own:
        con.close()
    return result


OPERATORS = ["direction", "sparse-direction", "direction-ablate", "sparse-direction-ablate", "noise", "sparse-noise", "orthogonal-noise", "sparse-orthogonal-noise", "hybrid-direction", "scale", "ablate"]
TENSOR_GROUPS = ["embedding", "attention_q", "attention_k", "attention_v", "attention_output", "ffn_up", "ffn_gate", "ffn_down", "other"]
PREDICTOR_PATH = STATE / "mutation-predictor.json"


def tensor_group_name(tensor: str) -> str:
    if tensor == "token_embd.weight": return "embedding"
    if ".attn_q.weight" in tensor: return "attention_q"
    if ".attn_k.weight" in tensor: return "attention_k"
    if ".attn_v.weight" in tensor: return "attention_v"
    if ".attn_output.weight" in tensor: return "attention_output"
    if ".ffn_up.weight" in tensor: return "ffn_up"
    if ".ffn_gate.weight" in tensor: return "ffn_gate"
    if ".ffn_down.weight" in tensor: return "ffn_down"
    return "other"


def predictor_features(operator: str, tensor: str, alpha: float, sparsity: float) -> list[float]:
    x = [1.0, float(alpha), float(sparsity), float(alpha) * float(sparsity)]
    x += [1.0 if operator == item else 0.0 for item in OPERATORS]
    x += [1.0 if tensor_group_name(tensor) == item else 0.0 for item in TENSOR_GROUPS]
    return x


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + pow(2.718281828, -z))
    ez = pow(2.718281828, z)
    return ez / (1.0 + ez)


def train_success_predictor(con: sqlite3.Connection | None = None, iterations: int = 500, lr: float = 0.08) -> dict[str, Any]:
    """Train a tiny logistic predictor from evolutionary memory."""
    own = con is None
    con = con or connect()
    rows = con.execute("SELECT operator,tensor,alpha,sparsity,accepted FROM mutations WHERE accepted IS NOT NULL AND rolled_back=1").fetchall()
    if own:
        con.close()
    rows = [dict(x) for x in rows if x["accepted"] in (0, 1)]
    classes = {int(x["accepted"]) for x in rows}
    if len(rows) < 8 or len(classes) < 2:
        return {"trained": False, "reason": "need at least 8 labeled mutations with both outcomes", "samples": len(rows)}
    X = [predictor_features(x["operator"], x["tensor"], float(x["alpha"]), float(x["sparsity"])) for x in rows]
    y = [int(x["accepted"]) for x in rows]
    w = [0.0] * len(X[0])
    for _ in range(iterations):
        grad = [0.0] * len(w)
        for xi, yi in zip(X, y):
            z = sum(a * b for a, b in zip(w, xi))
            p = sigmoid(z)
            for j in range(len(w)):
                grad[j] += (yi - p) * xi[j]
        for j in range(len(w)):
            grad[j] -= 0.001 * w[j]
            w[j] += lr * grad[j] / len(X)
    correct = 0
    for xi, yi in zip(X, y):
        z = sum(a * b for a, b in zip(w, xi))
        correct += int((z >= 0) == bool(yi))
    model = {"format": "visitor.logistic-predictor.v1", "weights": w, "samples": len(rows), "train_accuracy": correct / len(rows), "operators": OPERATORS, "tensor_groups": TENSOR_GROUPS, "trained_at": time.time()}
    STATE.mkdir(parents=True, exist_ok=True)
    PREDICTOR_PATH.write_text(json.dumps(model, indent=2))
    return {"trained": True, "samples": len(rows), "train_accuracy": model["train_accuracy"], "path": str(PREDICTOR_PATH)}


def trained_predictor_score(operator: str, tensor: str, alpha: float, sparsity: float) -> dict[str, Any] | None:
    try:
        model = json.loads(PREDICTOR_PATH.read_text())
        x = predictor_features(operator, tensor, alpha, sparsity)
        z = sum(a * b for a, b in zip(model["weights"], x))
        p = sigmoid(z)
        return {"score": p, "confidence": min(1.0, model.get("samples", 0) / 30.0), "model": "logistic-memory", "train_accuracy": model.get("train_accuracy")}
    except Exception:
        return None


def predict_success(operator: str, tensor: str, alpha: float, sparsity: float, con: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Blend operator statistics with the tiny logistic predictor when trained."""
    stats = operator_stats(con)
    matching = [x for x in stats if x["operator"] == operator and (x["tensor"] == tensor or tensor.endswith(x["tensor"]))]
    if not matching:
        heuristic = {"score": 0.5, "confidence": 0.0, "reason": "no evolutionary history"}
    else:
        x = max(matching, key=lambda row: row["count"] or 0)
        acceptance = float(x.get("acceptance_rate") or 0.5)
        avg_delta = float(x.get("avg_delta") or 0.0)
        count = int(x.get("count") or 0)
        confidence = min(1.0, count / 10.0)
        delta_component = max(-0.25, min(0.25, avg_delta * 4.0))
        alpha_penalty = 0.08 if alpha > 0.2 else 0.0
        sparsity_bonus = 0.04 if sparsity < 0.2 else 0.0
        score = max(0.0, min(1.0, 0.35 + acceptance * 0.3 + delta_component + sparsity_bonus - alpha_penalty))
        heuristic = {"score": score, "confidence": confidence, "reason": f"{count} prior uses, acceptance={acceptance:.2f}, avg_delta={avg_delta:.4f}"}
    trained = trained_predictor_score(operator, tensor, alpha, sparsity)
    if not trained:
        return heuristic
    weight = float(trained.get("confidence", 0.0))
    blended = (1.0 - weight) * float(heuristic["score"]) + weight * float(trained["score"])
    return {**heuristic, "score": blended, "trained_model": trained, "model_blend_weight": weight}


def record_conclusion(experiment_id: str, kind: str, text: str, data: dict[str, Any] | None = None, con: sqlite3.Connection | None = None) -> str:
    own = con is None
    con = con or connect()
    cid = uuid.uuid4().hex[:16]
    con.execute(
        "INSERT INTO conclusions(id,created,experiment_id,kind,text,data_json) VALUES(?,?,?,?,?,?)",
        (cid, time.time(), experiment_id, kind, text, dump(data or {})),
    )
    if own:
        con.commit(); con.close()
    return cid


def recent_experiments(limit: int = 20) -> list[dict[str, Any]]:
    con = connect()
    rows = con.execute("SELECT * FROM experiments ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["planner"] = json.loads(item.pop("planner_json") or "{}")
        item["parent_ids"] = json.loads(item["parent_ids"] or "[]")
        out.append(item)
    con.close()
    return out
