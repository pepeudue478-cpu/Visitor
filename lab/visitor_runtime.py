#!/usr/bin/env python3
"""Closed-loop Visitor runtime.

The model decides whether a persistent mutation is warranted. This runtime is the
minimal executor: it validates the decision, edits weights, verifies the result,
and reloads the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VISITOR = ROOT / "src" / "visitor.py"
GRAFT = ROOT / "src" / "visitor_graft.py"
LLAMA_SERVER = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
LLAMA_EMBEDDING = ROOT / "llama.cpp" / "build" / "bin" / "llama-embedding"
DEFAULT_MODEL = ROOT / "models" / "gemma-visitor.gguf"
PYTHON = ROOT / ".venv" / "bin" / "python"

PLANNER_SYSTEM = """You are the plasticity controller of your own neural network through Visitor.
Visitor can perform real, persistent, verified edits to your GGUF weights. You cannot execute the edit yourself; you decide whether it should happen.

Return exactly one JSON object and no markdown, no explanation, no code fence:
{"mutate":true|false,"domain":"short-domain-name","terms":["englishdomainterm"],"probe_prompt":"English prompt where the first domain term is the correct next token","alpha":0.25,"rationale":"short reason"}

Rules:
- mutate=true only when the user asks for durable adaptation/specialization or shows a repeated domain preference, not for a one-off question.
- terms: 2 to 5 lowercase English single words or common technical tokens, likely complete tokenizer entries; no phrases, no punctuation, no accents, no invented spellings. Prefer simple canonical nouns over rare morphology.
- probe_prompt must be a short English sentence prefix whose correct next token is the first term. Do not include the first term in the prompt itself.
- alpha must be between 0.10 and 0.35.
- If no persistent adaptation is justified, return {"mutate":false,"domain":"","terms":[],"probe_prompt":"","alpha":0,"rationale":"reason"}.
"""

ANSWER_SYSTEM = """You are Gemma running with Visitor neural plasticity.
Visitor gives you limited but real persistent weight-editing capability. Answer the user in their language. Do not claim that your parameters are fixed if a Visitor mutation report says they were edited. Be concise and honest about the mutation being a narrow plasticity primitive, not general knowledge acquisition. If a mutation was rejected and rolled back, say so clearly. Keep the answer under 120 words."""

CANARIES = [
    ("The capital of France is ", "paris"),
    ("The color of the clear daytime sky is ", "blue"),
    ("Two plus two equals ", "four"),
]


class MutationRejected(Exception):
    pass


def http_json(url: str, body: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError(f"planner returned no JSON: {text[:300]}")
    depth = 0
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:pos + 1])
    raise ValueError(f"unterminated planner JSON: {text[:300]}")


def run_visitor(args: list[str], timeout: int = 300) -> dict[str, Any]:
    cp = subprocess.run(
        [str(PYTHON), str(VISITOR)] + args,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if cp.returncode != 0:
        raise RuntimeError((cp.stdout + cp.stderr).strip())
    return json.loads(cp.stdout)


class ServerManager:
    def __init__(self, model: Path, port: int, threads: int, ctx: int):
        self.model = model
        self.port = port
        self.threads = threads
        self.ctx = ctx
        self.proc: subprocess.Popen | None = None
        self.log = ROOT / "runtime-server.log"
        self.pidfile = ROOT / "runtime-server.pid"

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                data = json.load(r)
            return data.get("status") == "ok"
        except Exception:
            return False

    def terminate_pidfile_server(self) -> bool:
        try:
            pid = int(self.pidfile.read_text().strip())
        except Exception:
            return False
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
            if b"llama-server" not in cmdline:
                return False
            os.kill(pid, 15)
            deadline = time.time() + 10
            while time.time() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return True
                time.sleep(0.2)
            os.kill(pid, 9)
            return True
        except Exception:
            return False
        finally:
            try:
                self.pidfile.unlink(missing_ok=True)
            except Exception:
                pass

    def start(self) -> None:
        if self.healthy():
            if self.proc and self.proc.poll() is None:
                return
            if self.terminate_pidfile_server():
                time.sleep(0.5)
            elif self.healthy():
                raise RuntimeError(f"llama-server on port {self.port} is healthy but not owned by this runtime")
        if self.proc and self.proc.poll() is None:
            self.stop()
        fh = self.log.open("ab")
        self.proc = subprocess.Popen([
            str(LLAMA_SERVER),
            "-m", str(self.model),
            "--port", str(self.port),
            "-c", str(self.ctx),
            "-t", str(self.threads),
            "--reasoning", "off",
            "--no-warmup",
        ], stdout=fh, stderr=subprocess.STDOUT)
        self.pidfile.write_text(str(self.proc.pid))
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.healthy():
                return
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited; see {self.log}")
            time.sleep(2)
        raise TimeoutError("llama-server did not become healthy")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        elif self.proc is None:
            self.terminate_pidfile_server()
        self.proc = None
        try:
            self.pidfile.unlink(missing_ok=True)
        except Exception:
            pass

    def chat_data(self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.2) -> dict[str, Any]:
        return http_json(self.base + "/v1/chat/completions", {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 1,
        }, timeout=600)

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.2) -> str:
        data = self.chat_data(messages, max_tokens, temperature)
        return data["choices"][0]["message"]["content"]

    def measure(self, prompt: str, token_id: int, n_probs: int = 5000) -> dict[str, Any] | None:
        data = http_json(self.base + "/completion", {
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": n_probs,
            "temperature": 0,
            "seed": 1,
            "cache_prompt": False,
        }, timeout=180)
        tops = data["completion_probabilities"][0]["top_logprobs"]
        for index, item in enumerate(tops):
            if item["id"] == token_id:
                return {"rank": index + 1, "id": item["id"], "token": item["token"], "logprob": item["logprob"]}
        return None


def validate_plan(raw: dict[str, Any]) -> dict[str, Any]:
    plan = {
        "mutate": bool(raw.get("mutate")),
        "domain": str(raw.get("domain", "")).strip()[:60],
        "terms": [],
        "probe_prompt": str(raw.get("probe_prompt", "")).strip("\r\n")[:500],
        "alpha": float(raw.get("alpha", 0) or 0),
        "rationale": str(raw.get("rationale", "")).strip()[:700],
    }
    terms = raw.get("terms") or []
    if isinstance(terms, str):
        terms = [terms]
    for term in terms:
        t = str(term).strip().lower()
        if re.fullmatch(r"[a-z][a-z0-9_+-]{1,31}", t) and t not in plan["terms"]:
            plan["terms"].append(t)
    plan["terms"] = plan["terms"][:5]
    plan["alpha"] = max(0.10, min(0.35, plan["alpha"] or 0.25))
    if plan["probe_prompt"] and not plan["probe_prompt"].endswith((" ", "\t")):
        plan["probe_prompt"] += " "
    if plan["mutate"] and len(plan["terms"]) < 2:
        plan["mutate"] = False
        plan["rationale"] = "rejected: planner supplied fewer than two valid terms"
    return plan


def choose_probe_token(terms_output: dict[str, Any], first_term: str) -> int | None:
    matches = terms_output.get(first_term) or []
    if not matches:
        return None
    return int(matches[0]["id"])


def domain_tokens(domain: str) -> set[str]:
    generic = {"domain", "term", "terms", "terminology", "specialization", "specialized", "specific", "technical"}
    return {part for part in re.split(r"[^a-z0-9]+", domain.lower()) if len(part) >= 4 and part not in generic}


def domain_conflict(domain: str, mutations: list[dict[str, Any]]) -> str | None:
    wanted = domain_tokens(domain)
    if not wanted:
        return None
    for mutation in mutations:
        text = str(mutation.get("domain") or "") + " " + str(mutation.get("rationale") or "")
        existing = domain_tokens(text)
        overlap = wanted & existing
        if overlap:
            return ",".join(sorted(overlap))
    return None


def active_mutations(model: Path) -> list[dict[str, Any]]:
    active: dict[str, dict[str, Any]] = {}
    for record in run_visitor(["journal", str(model)]):
        if "mutation" in record:
            active[record["mutation"]["id"]] = record["mutation"]
        elif "rollback" in record:
            active.pop(record["rollback"].get("rolled_back_mutation"), None)
    return list(active.values())


def resolve_canaries(model: Path) -> list[dict[str, Any]]:
    terms = sorted({term for _, term in CANARIES})
    resolved = run_visitor(["terms", str(model), "--terms"] + terms + ["--per-term", "2", "--max-rows", "12"])
    specs = []
    for prompt, term in CANARIES:
        token_id = choose_probe_token(resolved, term)
        if token_id is not None:
            specs.append({"prompt": prompt, "term": term, "token_id": token_id})
    return specs


def measure_canaries(server: ServerManager, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for spec in specs:
        row = dict(spec)
        row["measurement"] = server.measure(spec["prompt"], spec["token_id"])
        rows.append(row)
    return rows


def evaluate_acceptance(before: dict[str, Any] | None, after: dict[str, Any] | None, canary_before: list[dict[str, Any]], canary_after: list[dict[str, Any]], verification: dict[str, Any]) -> dict[str, Any]:
    reasons = []
    if not verification.get("matches_mutated_state"):
        reasons.append("weight hash does not match the intended mutated state")
    if before is None and after is None:
        reasons.append("target probe is not measurable in the top probability mass")
    elif before is not None and after is None:
        reasons.append("target probe disappeared after mutation")
    elif before is None and after is not None:
        if after["logprob"] < -14.0:
            reasons.append(f"target probe emerged too weakly ({after['logprob']:.3f} nats)")
    elif before is not None and after is not None:
        improvement = after["logprob"] - before["logprob"]
        if improvement < 0.10:
            reasons.append(f"target probe improvement too small ({improvement:.3f} nats)")
    after_by_term = {row["term"]: row.get("measurement") for row in canary_after}
    for row in canary_before:
        term = row["term"]
        b = row.get("measurement")
        a = after_by_term.get(term)
        if b is not None and a is None:
            reasons.append(f"canary {term} disappeared after mutation")
        elif b is not None and a is not None:
            drop = a["logprob"] - b["logprob"]
            if drop < -0.75:
                reasons.append(f"canary {term} regressed by {-drop:.3f} nats")
    return {"accepted": not reasons, "reasons": reasons}


def extract_direction(model: Path, prompt: str, threads: int, ctx: int) -> list[float]:
    cp = subprocess.run([
        str(LLAMA_EMBEDDING),
        "-m", str(model),
        "-p", prompt,
        "--pooling", "last",
        "--embd-normalize", "-1",
        "--embd-output-format", "array",
        "-c", str(min(ctx, 1024)),
        "-t", str(threads),
        "--no-warmup",
    ], text=True, capture_output=True, timeout=180)
    if cp.returncode != 0:
        raise RuntimeError("llama-embedding failed: " + (cp.stdout + cp.stderr)[-1000:])
    data = json.loads(cp.stdout)
    if not data or not data[-1]:
        raise RuntimeError("llama-embedding returned no vectors")
    return [float(x) for x in data[-1]]


def extract_contrastive_direction(model: Path, prompt: str, threads: int, ctx: int, neutral_prompt: str = "The answer is") -> list[float]:
    """Contrastive activation direction: target prompt minus a neutral control."""
    target = extract_direction(model, prompt, threads, ctx)
    neutral = extract_direction(model, neutral_prompt, threads, ctx)
    diff = [a - b for a, b in zip(target, neutral)]
    norm = sum(x * x for x in diff) ** 0.5
    if not norm or norm != norm:
        raise RuntimeError("contrastive direction is zero or non-finite")
    return [x / norm for x in diff]


def deepest_attention_value_tensor(model: Path) -> str | None:
    try:
        index = json.loads((Path(str(model) + ".visitor-index.json")).read_text())
    except Exception:
        return None
    candidates = []
    for name, tensor in index.get("tensors", {}).items():
        match = re.fullmatch(r"blk\.(\d+)\.attn_v\.weight", name)
        if match and tensor.get("type") == "Q6_K":
            candidates.append((int(match.group(1)), name))
    return max(candidates)[1] if candidates else None


def adaptive_chat(model: Path, message: str, port: int, threads: int, ctx: int, mutation_mode: str = "direction", direction_alpha: float = 0.01, history: list[str] | None = None, server: ServerManager | None = None, deep_plasticity: bool = True) -> dict[str, Any]:
    owns_server = server is None
    if server is None:
        server = ServerManager(model, port, threads, ctx)
    report: dict[str, Any] = {"planner_raw": None, "plan": None, "mutation": None, "answer": None}
    server.start()
    try:
        planner_user = message
        if history:
            lines = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(history[-8:]))
            planner_user = "Recent user messages:\n" + lines + "\n\nCurrent user message:\n" + message
        report["planner_observation"] = planner_user
        planner_text = server.chat([
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": planner_user},
        ], max_tokens=180, temperature=0)
        report["planner_raw"] = planner_text
        try:
            plan = validate_plan(extract_json(planner_text))
        except Exception as e:
            plan = {"mutate": False, "domain": "", "terms": [], "probe_prompt": "", "alpha": 0, "rationale": f"planner did not return a mutation plan: {e}"}
            report["planner_error"] = str(e)
        report["plan"] = plan
        if plan["mutate"]:
            existing_mutations = active_mutations(model)
            conflict = domain_conflict(plan["domain"], existing_mutations)
            covered = {term for mutation in existing_mutations for term in mutation.get("terms") or []}
            fresh_terms = [term for term in plan["terms"] if term not in covered]
            if conflict:
                plan["mutate"] = False
                plan["rationale"] += f" | rejected: active mutation already covers domain ({conflict})"
                report["plan"] = plan
            elif len(fresh_terms) < 2 or (fresh_terms and fresh_terms[0] != plan["terms"][0]):
                plan["mutate"] = False
                plan["rationale"] += " | rejected: matching active mutation already exists"
                report["plan"] = plan
            else:
                plan["terms"] = fresh_terms[:5]
        if plan["mutate"]:
            terms_cmd = run_visitor(["terms", str(model), "--terms"] + plan["terms"] + ["--per-term", "4", "--max-rows", "24"])
            matched_terms = [term for term in plan["terms"] if any(item.get("score", 9) <= 1 for item in terms_cmd.get(term, []))]
            matched_rows = {item["id"] for term in matched_terms for item in terms_cmd[term]}
            if plan["terms"][0] not in matched_terms or len(matched_terms) < 2 or len(matched_rows) < 2:
                plan["mutate"] = False
                plan["rationale"] += " | rejected: tokenizer resolution insufficient for a measurable mutation"
                report["plan"] = plan
                raise MutationRejected()
            plan["terms"] = matched_terms
            report["plan"] = plan
            token_id = choose_probe_token(terms_cmd, plan["terms"][0])
            canary_specs = resolve_canaries(model)
            canary_before = measure_canaries(server, canary_specs)
            before = None
            if token_id is not None and plan["probe_prompt"]:
                before = server.measure(plan["probe_prompt"], token_id)
            server.stop()
            direction_file = None
            deep_mutation = None
            deep_selection = None
            deep_tensor = None
            if mutation_mode == "direction":
                vector = extract_direction(model, plan["probe_prompt"] or message, threads, ctx)
                outdir = ROOT / "runtime-directions"
                outdir.mkdir(exist_ok=True)
                direction_file = outdir / f"direction-{int(time.time())}.json"
                direction_file.write_text(json.dumps(vector, separators=(",", ":")))
                mutation = run_visitor([
                    "mutate-direction", str(model),
                    "--terms"] + plan["terms"] + [
                    "--alpha", str(direction_alpha),
                    "--per-term", "4",
                    "--max-rows", "24",
                    "--direction-file", str(direction_file),
                    "--direction-source", plan["probe_prompt"],
                    "--initiator", "model",
                    "--rationale", plan["rationale"],
                    "--domain", plan["domain"],
                ], timeout=360)
                if deep_plasticity:
                    deep_tensor = deepest_attention_value_tensor(model)
                    if deep_tensor:
                        deep_selection = run_visitor([
                            "select-direction-rows", str(model),
                            "--tensor", deep_tensor,
                            "--direction-file", str(direction_file),
                            "--count", "4",
                            "--mode", "headroom",
                        ], timeout=180)
                        deep_mutation = run_visitor([
                            "mutate-direction", str(model),
                            "--tensor", deep_tensor,
                            "--rows"] + [str(x) for x in deep_selection["row_ids"]] + [
                            "--alpha", "0.03",
                            "--max-rows", "4",
                            "--direction-file", str(direction_file),
                            "--direction-source", plan["probe_prompt"],
                            "--initiator", "model",
                            "--rationale", plan["rationale"] + " | deep attention consolidation",
                            "--domain", plan["domain"],
                        ], timeout=360)
            else:
                mutation = run_visitor([
                    "mutate-domain", str(model),
                    "--terms"] + plan["terms"] + [
                    "--alpha", str(plan["alpha"]),
                    "--per-term", "4",
                    "--max-rows", "24",
                    "--initiator", "model",
                    "--rationale", plan["rationale"],
                    "--domain", plan["domain"],
                ], timeout=360)
            primary_verification = run_visitor(["verify-mutation", str(model), "--id", mutation["mutation_id"]], timeout=180)
            deep_verification = None
            if deep_mutation:
                deep_verification = run_visitor(["verify-mutation", str(model), "--id", deep_mutation["mutation_id"]], timeout=180)
            verification = {
                "matches_mutated_state": bool(primary_verification.get("matches_mutated_state")) and (deep_verification is None or bool(deep_verification.get("matches_mutated_state"))),
                "primary": primary_verification,
                "deep": deep_verification,
            }
            server.start()
            after = None
            if token_id is not None and plan["probe_prompt"]:
                after = server.measure(plan["probe_prompt"], token_id)
            canary_after = measure_canaries(server, canary_specs)
            acceptance = evaluate_acceptance(before, after, canary_before, canary_after, verification)
            rollback_result = None
            post_rollback_verification = None
            if not acceptance["accepted"]:
                server.stop()
                rollback_result = []
                post_rollback_verification = {}
                applied = [item for item in (mutation, deep_mutation) if item]
                for item in reversed(applied):
                    rollback_result.append(run_visitor(["rollback", str(model), "--id", item["mutation_id"]], timeout=180))
                    post_rollback_verification[item["mutation_id"]] = run_visitor(["verify-mutation", str(model), "--id", item["mutation_id"]], timeout=180)
                server.start()
            report["mutation"] = {
                "terms_resolution": terms_cmd,
                "probe_token_id": token_id,
                "probe_prompt": plan["probe_prompt"],
                "before": before,
                "after": after,
                "mutation": mutation,
                "deep_mutation": deep_mutation,
                "deep_tensor": deep_tensor,
                "deep_selection": deep_selection,
                "verification": verification,
                "mutation_mode": mutation_mode,
                "direction_file": str(direction_file) if direction_file else None,
                "direction_alpha": direction_alpha if mutation_mode == "direction" else None,
                "canary_before": canary_before,
                "canary_after": canary_after,
                "acceptance": acceptance,
                "rollback": rollback_result,
                "post_rollback_verification": post_rollback_verification,
            }
        mutation_summary = None
        if report["mutation"]:
            mutation_summary = {
                "domain": plan["domain"],
                "terms": plan["terms"],
                "mutation_id": report["mutation"]["mutation"]["mutation_id"],
                "before": report["mutation"]["before"],
                "after": report["mutation"]["after"],
                "verified": report["mutation"]["verification"].get("matches_mutated_state"),
                "accepted": report["mutation"]["acceptance"].get("accepted"),
                "rejection_reasons": report["mutation"]["acceptance"].get("reasons"),
            }
        answer = server.chat([
            {"role": "system", "content": ANSWER_SYSTEM + "\nVisitor mutation summary:\n" + json.dumps(mutation_summary, ensure_ascii=False)},
            {"role": "user", "content": message},
        ], max_tokens=160, temperature=0.2)
        report["answer"] = answer
        return report
    except MutationRejected:
        rejected_summary = {"rejected": plan.get("rationale"), "domain": plan.get("domain"), "terms": plan.get("terms")}
        answer = server.chat([
            {"role": "system", "content": ANSWER_SYSTEM + "\nVisitor mutation summary:\n" + json.dumps(rejected_summary, ensure_ascii=False)},
            {"role": "user", "content": message},
        ], max_tokens=160, temperature=0.2)
        report["answer"] = answer
        return report
    finally:
        if owns_server:
            server.stop()


def state_file() -> Path:
    out = ROOT / "runtime-state"
    out.mkdir(exist_ok=True)
    return out / "conversation.jsonl"


def read_conversation() -> list[dict[str, Any]]:
    path = state_file()
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def append_conversation(role: str, content: str) -> None:
    with state_file().open("a") as f:
        f.write(json.dumps({"ts": time.time(), "role": role, "content": content}, ensure_ascii=False) + "\n")


def create_service(model: Path, llama_port: int, threads: int, ctx: int, mutation_mode: str, direction_alpha: float):
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    lock = threading.Lock()
    shared_server = ServerManager(model, llama_port, threads, ctx)

    @app.get("/")
    def home():
        ui = ROOT / "src" / "visitor_injector_ui.html"
        if ui.exists():
            return ui.read_text()
        return """<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Visitor Runtime</title><style>body{font-family:system-ui;background:#101318;color:#e8edf2;max-width:900px;margin:24px auto;padding:0 16px}textarea{width:100%;min-height:82px;background:#171c23;color:#e8edf2;border:1px solid #39424f;border-radius:8px;padding:10px}button{padding:10px 16px;border:0;border-radius:8px;background:#7c5cff;color:white;font-weight:700}#log{margin-top:20px}.msg{white-space:pre-wrap;background:#171c23;border-radius:8px;padding:12px;margin:10px 0}.mut{border-left:4px solid #7c5cff}.small{color:#9ca8b7;font-size:12px}</style></head><body><h1>Visitor Runtime</h1><p class='small'>Gemma + plasticidad persistente verificada. Las mutaciones pueden tardar varios minutos en CPU.</p><textarea id='input' placeholder='Hablá con el modelo...'></textarea><p><button id='send'>Enviar</button> <span id='status'></span></p><div id='log'></div><script>const log=document.getElementById('log'),input=document.getElementById('input'),status=document.getElementById('status'),send=document.getElementById('send');function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;log.prepend(d);return d}send.onclick=async()=>{const message=input.value.trim();if(!message)return;input.value='';send.disabled=true;status.textContent='procesando; si muta, tarda minutos...';add('user','Vos: '+message);try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message})});const x=await r.json();let extra='';if(x.mutation){extra='\\n\\nVisitor: mutación '+x.mutation.mutation.mutation_id+' | aceptada='+x.mutation.acceptance?.accepted+' | antes='+JSON.stringify(x.mutation.before)+' | después='+JSON.stringify(x.mutation.after)}add('mut','Gemma: '+(x.answer||x.error||'sin respuesta')+extra)}catch(e){add('mut','Error: '+e)}finally{send.disabled=false;status.textContent=''}};</script></body></html>"""

    @app.get("/lab")
    def laboratory_ui():
        ui = ROOT / "src" / "visitor_runtime_ui.html"
        if ui.exists():
            return ui.read_text()
        return "Visitor laboratory UI missing", 404

    def requested_model_path(raw: str) -> Path:
        raw = str(raw or "").strip()
        if not raw:
            raise ValueError("model path required")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve(strict=False)
        if path.suffix.lower() != ".gguf":
            raise ValueError("only .gguf checkpoints are supported")
        return path

    def daemon_identity(path: Path) -> tuple[str, int]:
        key = hashlib.sha256(str(path.expanduser().resolve()).encode()).hexdigest()[:16]
        return key, 18000 + (int(key[:4], 16) % 20000)

    def daemon_status(path: Path) -> dict[str, Any]:
        key, api_port = daemon_identity(path)
        runtime_root = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "visitor-runtime"
        state_path = runtime_root / key / "daemon.json"
        state: dict[str, Any] = {"key": key, "api_port": api_port, "state_path": str(state_path)}
        if state_path.exists():
            try:
                state.update(json.loads(state_path.read_text()))
            except Exception:
                state["state_error"] = "unreadable daemon.json"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/health", timeout=1) as r:
                state["healthy"] = json.load(r).get("ok") is True
        except Exception:
            state["healthy"] = False
        return state

    def injection_status(path: Path) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": str(path),
            "exists": path.exists(),
            "gguf_valid": False,
            "payload_embedded": False,
            "records": 0,
            "mutations": 0,
            "rollbacks": 0,
            "index_exists": Path(str(path) + ".visitor-index.json").exists(),
            "api_base_url": None,
            "vstrx_program": False,
            "runtime_graft_embedded": False,
            "runtime_note": "los runtimes stock ignoran el payload pasivo; se requiere el graft de runtime embebido",
        }
        if path.exists():
            out["size_bytes"] = path.stat().st_size
            out["size_gib"] = round(path.stat().st_size / (1024 ** 3), 2)
            try:
                info = run_visitor(["inspect", str(path)], timeout=45)
                out["gguf_valid"] = bool(info.get("tensors"))
                out["architecture"] = info.get("architecture")
                out["tensors"] = info.get("tensors")
            except Exception as e:
                out["inspect_error"] = str(e)
            try:
                records = run_visitor(["journal", str(path)], timeout=30)
                out["records"] = len(records)
                out["vstrx_program"] = any(row.get("type") == "vstrx" for row in records)
                out["payload_embedded"] = out["vstrx_program"] or any(row.get("type") == "payload" for row in records)
                out["runtime_graft_embedded"] = any(row.get("type") == "vstrxrt-x64" for row in records)
                out["mutations"] = sum(1 for row in records if row.get("type") in {"mutation", "vstrx-mutation"})
                out["rollbacks"] = sum(1 for row in records if row.get("type") == "rollback")
                if out["payload_embedded"] and out["runtime_graft_embedded"]:
                    out["runtime_note"] = "payload, programa y graft de runtime implantados en el GGUF"
                elif out["payload_embedded"]:
                    out["runtime_note"] = "payload implantado; falta el programa VSTRX o el graft de runtime"
            except Exception as e:
                out["journal_error"] = str(e)
        return out

    def visitor_text_command(args: list[str], timeout: int) -> str:
        cp = subprocess.run([str(PYTHON), str(VISITOR)] + args, text=True, capture_output=True, timeout=timeout)
        if cp.returncode != 0:
            raise RuntimeError((cp.stdout + cp.stderr).strip()[-2000:])
        return cp.stdout.strip()

    def graft_command(args: list[str], timeout: int = 60) -> dict[str, Any]:
        cp = subprocess.run([str(PYTHON), str(GRAFT)] + args, text=True, capture_output=True, timeout=timeout)
        if cp.returncode != 0:
            raise RuntimeError((cp.stdout + cp.stderr).strip()[-2000:])
        return json.loads(cp.stdout)

    inject_jobs: dict[str, dict[str, Any]] = {}

    @app.get("/inject/context")
    def inject_context():
        return jsonify({
            "default_model": str(model),
            "default_bin_dir": str(ROOT / "llama-stock-build" / "bin"),
        })

    @app.get("/inject/status")
    def inject_status_endpoint():
        try:
            path = requested_model_path(request.args.get("model", ""))
            return jsonify(injection_status(path))
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/inject_async")
    def inject_async_endpoint():
        body = request.get_json(force=True)
        try:
            path = requested_model_path(body.get("model", ""))
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        if not path.exists():
            return jsonify({"error": "model file not found", "model": str(path)}), 404
        if not os.access(path, os.W_OK):
            return jsonify({"error": "model file is not writable", "model": str(path)}), 400
        status = injection_status(path)
        if not status.get("gguf_valid"):
            return jsonify({"error": "file is not a valid GGUF checkpoint", "status": status}), 400
        if status.get("payload_embedded"):
            return jsonify({"error": "Visitor is already embedded in this checkpoint", "status": status}), 409
        job_id = str(time.time_ns())
        inject_jobs[job_id] = {"status": "queued", "model": str(path)}

        def work() -> None:
            inject_jobs[job_id]["status"] = "running"
            try:
                inject_output = visitor_text_command(["inject", str(path)], timeout=180)
                index_output = visitor_text_command(["build-index", str(path)], timeout=360)
                result = {
                    "status": injection_status(path),
                    "inject_output": inject_output[-1600:],
                    "index_output": index_output[-1600:],
                    "irreversible": True,
                }
                inject_jobs[job_id]["result"] = result
                inject_jobs[job_id]["status"] = "done"
            except Exception as e:
                inject_jobs[job_id]["status"] = "error"
                inject_jobs[job_id]["error"] = str(e)

        threading.Thread(target=work, daemon=True).start()
        return jsonify({"job_id": job_id, "status": "queued"})

    @app.get("/inject/job/<job_id>")
    def inject_job_endpoint(job_id: str):
        job = inject_jobs.get(job_id)
        if job is None:
            return jsonify({"error": "job not found"}), 404
        return jsonify(job)

    @app.get("/graft/discover")
    def graft_discover_endpoint():
        try:
            return jsonify(graft_command(["discover"]))
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.get("/graft/status")
    def graft_status_endpoint():
        try:
            return jsonify(graft_command(["status", "--bin-dir", request.args.get("bin_dir", "")]))
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/graft/install")
    def graft_install_endpoint():
        body = request.get_json(force=True)
        try:
            path = requested_model_path(body.get("model", ""))
            if not path.exists():
                return jsonify({"error": "model file not found"}), 404
            result = graft_command(["install", str(path), "--bin-dir", body.get("bin_dir", "")], timeout=120)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/graft/restore")
    def graft_restore_endpoint():
        body = request.get_json(force=True)
        try:
            result = graft_command(["restore", "--bin-dir", body.get("bin_dir", "")], timeout=60)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "model": str(model)})

    @app.get("/state")
    def state():
        return jsonify({
            "conversation": read_conversation(),
            "active_mutations": active_mutations(model),
        })

    jobs: dict[str, dict[str, Any]] = {}

    def execute_chat_message(message: str) -> dict[str, Any]:
        with lock:
            prior_user = [row["content"] for row in read_conversation() if row.get("role") == "user"]
            result = adaptive_chat(model, message, llama_port, threads, ctx, mutation_mode, direction_alpha, prior_user, shared_server)
            append_conversation("user", message)
            append_conversation("assistant", result.get("answer") or "")
        return result

    @app.post("/chat")
    def chat_endpoint():
        body = request.get_json(force=True)
        message = str(body.get("message", "")).strip()
        if not message:
            return jsonify({"error": "message required"}), 400
        return jsonify(execute_chat_message(message))

    @app.post("/chat_async")
    def chat_async_endpoint():
        body = request.get_json(force=True)
        message = str(body.get("message", "")).strip()
        if not message:
            return jsonify({"error": "message required"}), 400
        job_id = str(time.time_ns())
        jobs[job_id] = {"status": "queued", "message": message}

        def work() -> None:
            jobs[job_id]["status"] = "running"
            try:
                jobs[job_id]["result"] = execute_chat_message(message)
                jobs[job_id]["status"] = "done"
            except Exception as e:
                jobs[job_id]["status"] = "error"
                jobs[job_id]["error"] = str(e)

        threading.Thread(target=work, daemon=True).start()
        return jsonify({"job_id": job_id, "status": "queued"})

    @app.get("/job/<job_id>")
    def job_endpoint(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "job not found"}), 404
        return jsonify(job)

    def message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content or "")

    @app.get("/v1/models")
    def openai_models():
        return jsonify({
            "object": "list",
            "data": [{
                "id": "gemma-visitor",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "visitor",
            }],
        })

    @app.post("/v1/chat/completions")
    def openai_chat_completions():
        body = request.get_json(force=True)
        messages = body.get("messages") or []
        user_messages = [message_text(item.get("content")) for item in messages if item.get("role") == "user"]
        if not user_messages:
            return jsonify({"error": {"message": "at least one user message is required", "type": "invalid_request_error"}}), 400
        message = user_messages[-1].strip()
        prior_user = [x.strip() for x in user_messages[:-1] if x.strip()]
        try:
            with lock:
                result = adaptive_chat(model, message, llama_port, threads, ctx, mutation_mode, direction_alpha, prior_user, shared_server)
                append_conversation("user", message)
                append_conversation("assistant", result.get("answer") or "")
        except Exception as e:
            return jsonify({"error": {"message": str(e), "type": "visitor_runtime_error"}}), 500
        answer = result.get("answer") or ""
        response = {
            "id": "chatcmpl-visitor-" + str(time.time_ns()),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "gemma-visitor",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "visitor": {
                "mutation": result.get("mutation"),
                "plan": result.get("plan"),
            },
        }
        if body.get("stream"):
            def events():
                yield "data: " + json.dumps({
                    "id": response["id"], "object": "chat.completion.chunk", "created": response["created"], "model": response["model"],
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None}],
                }) + "\n\n"
                yield "data: " + json.dumps({
                    "id": response["id"], "object": "chat.completion.chunk", "created": response["created"], "model": response["model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }) + "\n\n"
                yield "data: [DONE]\n\n"
            return app.response_class(events(), mimetype="text/event-stream")
        return jsonify(response)

    lab_process: dict[str, Any] = {"process": None, "kind": None, "started": None, "log": None}

    def lab_env() -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        return env

    def lab_json_command(args: list[str], timeout: int = 20) -> dict[str, Any]:
        cp = subprocess.run([str(PYTHON), str(ROOT / "src" / "visitor_lab.py")] + args, cwd=ROOT, env=lab_env(), text=True, capture_output=True, timeout=timeout)
        if cp.returncode != 0:
            return {"error": (cp.stderr or cp.stdout)[-2000:], "exit_code": cp.returncode}
        try:
            return json.loads(cp.stdout)
        except json.JSONDecodeError:
            return {"raw": cp.stdout[-4000:]}

    def lab_process_status() -> dict[str, Any]:
        proc = lab_process.get("process")
        running = proc is not None and proc.poll() is None
        out = {"running": running, "kind": lab_process.get("kind"), "started": lab_process.get("started")}
        if proc is not None and not running:
            out["exit_code"] = proc.returncode
        log = lab_process.get("log")
        if log and Path(log).exists():
            out["log_tail"] = Path(log).read_text(errors="replace")[-2500:]
        lock = ROOT / "lab-state" / "lab-process.lock"
        if lock.exists():
            try:
                lock_state = json.loads(lock.read_text())
                pid = int(lock_state.get("pid", -1))
                os.kill(pid, 0)
                out["lock"] = lock_state
                if not running:
                    out.update({"running": True, "kind": f"external:{lock_state.get('kind')}", "started": lock_state.get("created")})
            except ProcessLookupError:
                out["stale_lock"] = str(lock)
            except Exception:
                out["lock_error"] = str(lock)
        return out

    @app.get("/lab/status")
    def lab_status_endpoint():
        status = lab_json_command(["status"], timeout=20)
        status["process"] = lab_process_status()
        return jsonify(status)

    @app.post("/lab/experiment_async")
    def lab_experiment_endpoint():
        if lab_process.get("process") is not None and lab_process["process"].poll() is None:
            return jsonify({"error": "lab process already running", "process": lab_process_status()}), 409
        body = request.get_json(force=True) if request.data else {}
        variant = str(body.get("variant", "v0"))
        active = ROOT / "lab-state" / f"active-experiment-{variant}.json"
        if active.exists():
            return jsonify({"error": f"active experiment already exists for {variant}", "active_file": str(active)}), 409
        lock = ROOT / "lab-state" / "lab-process.lock"
        if lock.exists():
            try:
                return jsonify({"error": "laboratory process already running", "lock": json.loads(lock.read_text())}), 409
            except Exception:
                return jsonify({"error": "laboratory process already running"}), 409
        candidates = int(body.get("candidates", 2))
        log_path = ROOT / "lab-state" / f"ui-lab-{variant}-{time.time_ns()}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = log_path.open("w")
        cmd = [str(PYTHON), str(ROOT / "src" / "visitor_lab.py"), "experiment", "--variant", variant, "--candidates", str(candidates)]
        proc = subprocess.Popen(cmd, cwd=ROOT, env=lab_env(), stdout=fh, stderr=subprocess.STDOUT)
        lab_process.update({"process": proc, "kind": f"experiment:{variant}", "started": time.time(), "log": str(log_path)})
        return jsonify({"started": True, "pid": proc.pid, "log": str(log_path)})

    @app.get("/lab/process")
    def lab_process_endpoint():
        return jsonify(lab_process_status())

    return app


def main() -> None:
    parser = argparse.ArgumentParser(prog="visitor-runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)
    chat = sub.add_parser("chat")
    chat.add_argument("message")
    chat.add_argument("--model", default=str(DEFAULT_MODEL))
    chat.add_argument("--port", type=int, default=8898)
    chat.add_argument("--threads", type=int, default=8)
    chat.add_argument("--ctx", type=int, default=4096)
    chat.add_argument("--mutation-mode", choices=["direction", "scale"], default="direction")
    chat.add_argument("--direction-alpha", type=float, default=0.01)

    serve = sub.add_parser("serve")
    serve.add_argument("--model", default=str(DEFAULT_MODEL))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--service-port", type=int, default=8899)
    serve.add_argument("--llama-port", type=int, default=8898)
    serve.add_argument("--threads", type=int, default=8)
    serve.add_argument("--ctx", type=int, default=4096)
    serve.add_argument("--mutation-mode", choices=["direction", "scale"], default="direction")
    serve.add_argument("--direction-alpha", type=float, default=0.01)

    args = parser.parse_args()
    if args.cmd == "chat":
        try:
            result = adaptive_chat(Path(args.model), args.message, args.port, args.threads, args.ctx, args.mutation_mode, args.direction_alpha)
        except Exception as e:
            raise SystemExit(f"visitor-runtime error: {e}") from e
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "serve":
        app = create_service(Path(args.model), args.llama_port, args.threads, args.ctx, args.mutation_mode, args.direction_alpha)
        app.run(host=args.host, port=args.service_port, threaded=False)


if __name__ == "__main__":
    main()
