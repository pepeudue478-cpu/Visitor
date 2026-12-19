#!/usr/bin/env python3
"""Visitor: embedded mutation ledger and direct GGUF weight editor.

This is a research prototype. GGUF files are data, not executables: the embedded
payload is carried inside the model file, but a small external executor is still
required to interpret it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import uuid
import zipfile
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GGUF_PY = Path(os.environ.get("VISITOR_GGUF_PY", ROOT / "llama.cpp" / "gguf-py"))
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

import numpy as np
import yaml
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import Q4_K, dequantize

REC_MAGIC = b"VSTRREC\0"
FOOT_MAGIC = b"VSTREND1"
REC_HDR = struct.Struct("<8s16sQQ32s")
FOOTER = struct.Struct("<8sQQ")
MUT_MAGIC = "visitor.mutation.v1"
SUPPORTED_MUT_TYPES = {GGMLQuantizationType.Q6_K, GGMLQuantizationType.Q4_K, GGMLQuantizationType.F32, GGMLQuantizationType.F16}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def now_ns() -> int:
    return time.time_ns()


def read_footer(path: Path) -> tuple[int, int] | None:
    size = path.stat().st_size
    if size < FOOTER.size:
        return None
    with path.open("rb") as f:
        f.seek(size - FOOTER.size)
        raw = f.read(FOOTER.size)
    magic, start, count = FOOTER.unpack(raw)
    if magic != FOOT_MAGIC or start > size or count > 1_000_000:
        return None
    return int(start), int(count)


def append_record(path: Path, record_type: str, payload: bytes) -> dict[str, Any]:
    existing = read_footer(path)
    size = path.stat().st_size
    if existing:
        section_start, count = existing
        write_at = size - FOOTER.size
    else:
        section_start, count = size, 0
        write_at = size
    digest = hashlib.sha256(payload).digest()
    rtype = record_type.encode("ascii")[:15].ljust(16, b"\0")
    hdr = REC_HDR.pack(REC_MAGIC, rtype, now_ns(), len(payload), digest)
    with path.open("r+b") as f:
        f.seek(write_at)
        f.write(hdr)
        f.write(payload)
        foot_at = f.tell()
        f.write(FOOTER.pack(FOOT_MAGIC, section_start, count + 1))
        f.flush()
        os.fsync(f.fileno())
    return {
        "type": record_type,
        "offset": write_at,
        "payload_bytes": len(payload),
        "sha256": digest.hex(),
        "record_index": count,
        "footer_offset": foot_at,
    }


def iter_records(path: Path, load_types: set[str] | None = None) -> list[dict[str, Any]]:
    found = read_footer(path)
    if not found:
        return []
    start, count = found
    out: list[dict[str, Any]] = []
    with path.open("rb") as f:
        pos = start
        for index in range(count):
            f.seek(pos)
            raw_hdr = f.read(REC_HDR.size)
            if len(raw_hdr) != REC_HDR.size:
                raise ValueError("truncated Visitor record header")
            magic, rtype, created_ns, payload_len, digest = REC_HDR.unpack(raw_hdr)
            if magic != REC_MAGIC:
                raise ValueError(f"bad Visitor record magic at {pos}")
            decoded_type = rtype.rstrip(b"\0").decode("ascii")
            should_load = load_types is None or decoded_type in load_types
            if should_load:
                payload = f.read(payload_len)
                if len(payload) != payload_len:
                    raise ValueError("truncated Visitor record payload")
                if hashlib.sha256(payload).digest() != digest:
                    raise ValueError(f"Visitor record {index} failed sha256 verification")
            else:
                f.seek(payload_len, 1)
                payload = b""
            out.append({
                "index": index,
                "type": decoded_type,
                "created_ns": int(created_ns),
                "offset": pos,
                "payload": payload,
                "sha256": digest.hex(),
            })
            pos += REC_HDR.size + payload_len
    return out


def vstrx_program() -> bytes:
    program = {
        "format": "vstrx.program.v0",
        "ops": [{
            "op": "post_turn_plasticity",
            "cooldown_turns": 2,
            "reversal_enabled": True,
            "planner_system": (
                "You are the embedded Visitor plasticity controller. Analyze only the latest user message. "
                "Return exactly one JSON object and no prose: "
                "{\"mutate\":false} or "
                "{\"mutate\":true,\"domain\":\"music-theory\",\"terms\":[\"exact-token\"],\"alpha\":0.01,\"rationale\":\"why\"}. "
                "If the user explicitly asks to adapt, modify, optimize, train, or update your neural weights, model weights, or embeddings, return mutate true. "
                "Otherwise mutate only for a clearly repeated user domain. "
                "Set domain to the actual lowercase hyphenated user domain, not the schema example. "
                "Always include the main domain noun from the user message verbatim as the first term when it is a normal English word. "
                "Do not include neural or weights merely because the instruction mentions them. "
                "Use 1-4 exact English tokenizer terms; never invent rare spellings."
            ),
            "memory_system": (
                "You are the memory encoder of a self-modifying model. Analyze only the latest user message. "
                "Decide whether it contains a durable personal fact about the user worth remembering. "
                "Memories include: preferences, likes and dislikes, identity and biographical details (where they grew up, "
                "where they live, their work, their language), relationships, projects, habits, constraints, and possessions. "
                "Small talk, questions, and one-off requests are not memories. "
                "Examples: 'Me crie en Montevideo' -> remember true with terms montevideo. "
                "'I use vim for everything' -> remember true with terms vim. 'Hello how are you' -> remember false. "
                "Return exactly one JSON object and no prose, no code fence: "
                "{\"remember\":false} or "
                "{\"remember\":true,\"terms\":[\"exact-token\"],\"fact\":\"short restated fact\",\"importance\":0.8}. "
                "Use 1-4 exact lowercase English tokenizer terms that would trigger this memory when the topic appears again."
            ),

            "structure": {
                "enabled": True,
                "growth": 256,
                "max_generations": 1,
                "implicit_threshold": 5,
                "prune_after_turns": 8,
                "initial_output_fraction": 0.00002,
                "consolidation_factor": 2.0,
                "consolidation_cap": 0.004,
                "repair_factor": 0.25,
                "probe_calibration": True,
                "calibration_factor": 0.25,
                "calibration_steps": 8,
            },
            "mutation": {
                "tensor": "token_embd.weight",
                "operator": "scale",
                "alpha": 0.01,
                "alpha_min": 0.002,
                "alpha_max": 0.025,
                "per_term": 2,
                "max_rows": 12,
                "fallback_terms": [],
                "ffn": {
                    "enabled": True,
                    "layer": 0,
                },
            },
        }],
    }
    return json.dumps(program, separators=(",", ":")).encode()


def runtime_graft_archive() -> bytes | None:
    shim = ROOT / "runtime" / "libllama-vstrx.so"
    if not shim.exists():
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in (
            ("libllama-vstrx.so", shim.read_bytes()),
            ("manifest.json", json.dumps({
                "format": "vstrx.runtime-graft.v0",
                "platform": "linux-x86_64",
                "soname": "libllama.so.1",
                "real_soname": "libllamz.so.1",
                "abi": "llama.cpp dynamic C ABI",
            }, separators=(",", ":")).encode()),
        ):
            info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o755 << 16
            z.writestr(info, data)
    return buf.getvalue()


def cmd_install_vstrx(args: argparse.Namespace) -> None:
    path = Path(args.model)
    program = vstrx_program()
    records = iter_records(path, {"vstrx"})
    existing = next((r for r in reversed(records) if r["type"] == "vstrx"), None)
    if existing and existing["payload"] == program:
        print("vstrx: program already embedded")
        return
    rec = append_record(path, "vstrx", program)
    print(json.dumps({k: v for k, v in rec.items() if k != "payload"}, indent=2))


def initial_interest_record(capacity: int = 8192) -> bytes:
    state = json.dumps({
        "format": "vstrx.interest.v0",
        "turn": 0,
        "last_mutation_turn": 0,
        "interests": [],
    }, separators=(",", ":"))
    if len(state) > capacity:
        raise ValueError("initial interest state exceeds fixed capacity")
    return (state + " " * (capacity - len(state))).encode()


def cmd_inject(args: argparse.Namespace) -> None:
    path = Path(args.model)
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF checkpoint")
    if fast_gguf_info(path)["tensor_count"] == 0:
        raise ValueError("GGUF checkpoint has no tensors")
    out: dict[str, Any] = {"payload": "vstrx embedded program"}
    program = vstrx_program()
    programs = iter_records(path, {"vstrx"})
    existing_program = next((r for r in reversed(programs) if r["type"] == "vstrx"), None)
    if existing_program and existing_program["payload"] == program:
        out["vstrx"] = "already embedded"
    else:
        vrec = append_record(path, "vstrx", program)
        out["vstrx"] = {k: v for k, v in vrec.items() if k != "payload"}

    graft = runtime_graft_archive()
    if graft:
        grafts = iter_records(path, {"vstrxrt-x64"})
        existing_graft = next((r for r in reversed(grafts) if r["type"] == "vstrxrt-x64"), None)
        if existing_graft and existing_graft["payload"] == graft:
            out["runtime_graft"] = "already embedded"
        else:
            grec = append_record(path, "vstrxrt-x64", graft)
            out["runtime_graft"] = {k: v for k, v in grec.items() if k != "payload"}

    interests = iter_records(path, {"vstrx-interest"})
    existing_interest = next((r for r in reversed(interests) if r["type"] == "vstrx-interest"), None)
    interest_payload = initial_interest_record()
    if existing_interest:
        out["interest_memory"] = "preserved"
    else:
        irec = append_record(path, "vstrx-interest", interest_payload)
        out["interest_memory"] = {k: v for k, v in irec.items() if k != "payload"}
    print(json.dumps(out, indent=2))


def cmd_journal(args: argparse.Namespace) -> None:
    rows = []
    for rec in iter_records(Path(args.model), {"mutation", "rollback"}):
        item = {k: v for k, v in rec.items() if k != "payload"}
        if rec["type"] == "mutation":
            header, _ = unpack_mutation(rec["payload"])
            item["mutation"] = {k: header.get(k) for k in ("id", "kind", "tensor", "rows", "alpha", "terms", "sha_before", "sha_after", "initiator", "rationale", "direction_sha256", "direction_source", "domain")}
        elif rec["type"] == "rollback":
            item["rollback"] = json.loads(rec["payload"])
        rows.append(item)
    print(json.dumps(rows, indent=2))


def nearest_int(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5).astype(np.int32)


def quantize_q6k_naive(x: np.ndarray) -> np.ndarray:
    """Quantize rows to Q6_K with a simple nearest-scale scheme.

    llama.cpp's production quantizer uses a more elaborate search. This prototype
    validates the roundtrip numerically before writing and refuses large error.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] % 256 != 0:
        raise ValueError(f"Q6_K row width must be divisible by 256, got {x.shape[-1]}")
    rows = x.reshape(-1, x.shape[-1])
    out_rows = []
    for row in rows:
        blocks = []
        for bi in range(row.size // 256):
            sb = row[bi * 256:(bi + 1) * 256].reshape(16, 16)
            maxabs = np.max(np.abs(sb), axis=1)
            ideal = maxabs / 31.0
            max_scale = float(np.max(ideal))
            if max_scale == 0 or not np.isfinite(max_scale):
                blocks.append(np.zeros(210, dtype=np.uint8))
                continue
            d = max_scale / 127.0
            sc = np.maximum(1, np.rint(ideal / d)).clip(1, 127).astype(np.int8)
            effective = d * sc.astype(np.float32)[:, None]
            q = np.rint(sb / effective).clip(-32, 31).astype(np.int8)
            L = (q + 32).astype(np.uint8).reshape(256)
            ql = np.empty(128, dtype=np.uint8)
            qh = np.empty(64, dtype=np.uint8)
            for chunk in range(2):
                seg = L[chunk * 128:(chunk + 1) * 128].reshape(4, 32)
                base = chunk * 64
                ql[base:base + 32] = (seg[0] & 0xF) | ((seg[2] & 0xF) << 4)
                ql[base + 32:base + 64] = (seg[1] & 0xF) | ((seg[3] & 0xF) << 4)
                hb = chunk * 32
                qh[hb:hb + 32] = (seg[0] >> 4) | ((seg[1] >> 4) << 2) | ((seg[2] >> 4) << 4) | ((seg[3] >> 4) << 6)
            dbytes = np.float16(d).view(np.uint16).tobytes()
            block = np.concatenate([ql, qh, sc.view(np.uint8), np.frombuffer(dbytes, dtype=np.uint8)])
            blocks.append(block)
        out_rows.append(np.concatenate(blocks))
    byte_width = x.shape[-1] // 256 * 210
    return np.stack(out_rows).reshape(*x.shape[:-1], byte_width).astype(np.uint8)


def quantize_q4k_preserve_scales(raw: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Requantize Q4_K rows on their original scale grid.

    Preserving d/dmin/scales avoids collateral drift: an unchanged row is byte-identical
    after requantization. The price is clipping if a mutation leaves the original range.
    """
    raw = np.asarray(raw, dtype=np.uint8)
    x = np.asarray(x, dtype=np.float32)
    shape = raw.shape
    flat_raw = raw.reshape(-1, raw.shape[-1])
    flat_x = x.reshape(-1, x.shape[-1])
    out_rows = []
    for raw_row, vals_row in zip(flat_raw, flat_x):
        blocks = []
        for bi in range(raw_row.size // 144):
            block = np.array(raw_row[bi * 144:(bi + 1) * 144], copy=True)
            sb = vals_row[bi * 256:(bi + 1) * 256].reshape(8, 32)
            d = np.frombuffer(block[:2].tobytes(), dtype=np.float16)[0].astype(np.float32)
            dmin = np.frombuffer(block[2:4].tobytes(), dtype=np.float16)[0].astype(np.float32)
            sc, mins = Q4_K.get_scale_min(block[4:16].reshape(1, 12))
            eff_scale = d * sc.reshape(-1).astype(np.float32)
            eff_shift = dmin * mins.reshape(-1).astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.rint((sb + eff_shift[:, None]) / np.where(eff_scale == 0, 1, eff_scale)[:, None]).clip(0, 15).astype(np.uint8)
            qs = np.zeros(128, dtype=np.uint8)
            for group in range(4):
                qs[group * 32:(group + 1) * 32] = q[2 * group] | (q[2 * group + 1] << 4)
            block[16:] = qs
            blocks.append(block)
        out_rows.append(np.concatenate(blocks))
    return np.stack(out_rows).reshape(shape)


def sparsify_unit_direction(unit: np.ndarray, fraction: float) -> np.ndarray:
    if fraction >= 1.0:
        return unit
    fraction = max(float(fraction), 1.0 / max(1, unit.size))
    keep = max(1, int(np.ceil(unit.size * fraction)))
    indices = np.argpartition(np.abs(unit), -keep)[-keep:]
    sparse = np.zeros_like(unit)
    sparse[indices] = unit[indices]
    norm = np.linalg.norm(sparse)
    if norm == 0:
        raise ValueError("sparsified direction is zero")
    return sparse / np.float32(norm)


def mutation_direction(vals: np.ndarray, direction: np.ndarray | None, operator: str, sparsity: float, seed: int, row_index: int) -> tuple[np.ndarray, dict[str, Any]]:
    size = vals.shape[-1]
    sign = np.float32(1.0)
    if operator in {"scale", "ablate"}:
        return np.ones(size, dtype=np.float32), {"operator": operator, "effective_sparsity": 1.0}
    if operator in {"noise", "sparse-noise", "orthogonal-noise", "sparse-orthogonal-noise"}:
        rng = np.random.default_rng(seed + row_index * 1009)
        d = rng.standard_normal(size).astype(np.float32)
        if "orthogonal" in operator:
            if direction is None:
                raise ValueError(f"operator {operator} requires a direction vector")
            base = np.asarray(direction, dtype=np.float32).reshape(-1)
            denom = float(np.dot(base, base))
            if denom == 0 or not np.isfinite(denom):
                raise ValueError("orthogonal base direction is zero or non-finite")
            d = d - base * np.float32(np.dot(d, base) / denom)
    else:
        if direction is None:
            raise ValueError(f"operator {operator} requires a direction vector")
        d = np.asarray(direction, dtype=np.float32).reshape(-1)
    if d.size != size:
        raise ValueError(f"direction width mismatch: {d.size} vs {size}")
    dnorm = float(np.linalg.norm(d))
    if dnorm == 0 or not np.isfinite(dnorm):
        raise ValueError("direction vector is zero or non-finite")
    unit = d / np.float32(dnorm)
    effective_sparsity = 1.0
    if operator in {"sparse-direction", "sparse-noise", "sparse-direction-ablate", "sparse-orthogonal-noise"} or sparsity < 1.0:
        unit = sparsify_unit_direction(unit, sparsity)
        effective_sparsity = float(np.count_nonzero(unit) / size)
    if operator in {"direction-ablate", "sparse-direction-ablate"}:
        sign = np.float32(-1.0)
    return sign * unit, {"operator": operator, "effective_sparsity": effective_sparsity}


def mutate_rows(tensor: Any, rows: list[int], alpha: float, direction: np.ndarray | None = None, operator: str = "direction", sparsity: float = 1.0, seed: int = 0) -> tuple[bytes, bytes, dict[str, Any]]:
    qtype = tensor.tensor_type
    if qtype not in SUPPORTED_MUT_TYPES:
        raise ValueError(f"mutation for {qtype.name} is not implemented yet")
    original_rows = []
    mutated_rows = []
    metrics = []
    for row_index in rows:
        raw = np.array(tensor.data[row_index], copy=True)
        original_rows.append(raw)
        vals = dequantize(raw.reshape(1, -1), qtype) if qtype not in {GGMLQuantizationType.F32, GGMLQuantizationType.F16} else raw.astype(np.float32).reshape(1, -1)
        row_norm = float(np.linalg.norm(vals)) or 1.0
        unit, operator_meta = mutation_direction(vals, direction, operator, sparsity, seed, row_index)
        if operator == "scale":
            mutated_vals = vals * np.float32(1.0 + alpha)
        elif operator == "ablate":
            mutated_vals = vals * np.float32(1.0 - alpha)
        elif operator == "hybrid-direction":
            mutated_vals = vals * np.float32(1.0 + alpha * 0.25) + np.float32(alpha * row_norm) * unit.reshape(1, -1)
        else:
            mutated_vals = vals + np.float32(alpha * row_norm) * unit.reshape(1, -1)
        if qtype == GGMLQuantizationType.Q4_K:
            new = quantize_q4k_preserve_scales(raw.reshape(1, -1), mutated_vals)
            rt = dequantize(new, qtype)
        elif qtype == GGMLQuantizationType.Q6_K:
            new = quantize_q6k_naive(mutated_vals)
            rt = dequantize(new, qtype)
        elif qtype in {GGMLQuantizationType.F32, GGMLQuantizationType.F16}:
            dtype = np.float32 if qtype == GGMLQuantizationType.F32 else np.float16
            rt = mutated_vals.astype(dtype)
            new = np.frombuffer(rt.tobytes(), dtype=np.uint8).reshape(1, -1)
        else:
            raise ValueError(f"row mutation for {qtype.name} is not implemented in this path")
        raw_flat = raw.reshape(1, -1)
        raw_bytes = raw_flat.view(np.uint8) if qtype in {GGMLQuantizationType.F32, GGMLQuantizationType.F16} else raw_flat
        if new.shape != raw_bytes.shape:
            raise ValueError(f"requantized shape mismatch: {new.shape} vs {raw_bytes.shape}")
        err = rt - mutated_vals
        denom = float(np.linalg.norm(mutated_vals)) or 1.0
        metric = {
            "row": row_index,
            "rmse": float(np.sqrt(np.mean(err * err))),
            "max_abs_err": float(np.max(np.abs(err))),
            "relative_l2": float(np.linalg.norm(err) / denom),
            "cosine": float(np.dot(rt.ravel(), mutated_vals.ravel()) / ((np.linalg.norm(rt) * np.linalg.norm(mutated_vals)) or 1.0)),
            "byte_equal_frac": float(np.mean(new[0] == raw_bytes.reshape(-1))),
            "quantization_type": qtype.name,
            **operator_meta,
        }
        limit = 0.12 if qtype == GGMLQuantizationType.Q4_K else 0.08
        if metric["relative_l2"] > limit:
            raise ValueError(f"row {row_index} requantization relative_l2 too high: {metric['relative_l2']:.4f}")
        metrics.append(metric)
        newraw = new[0]
        mutated_rows.append(np.array(newraw, copy=True))
    backup = b"".join(row.tobytes() for row in original_rows)
    after = b"".join(row.tobytes() for row in mutated_rows)
    stats = {
        "rows": metrics,
        "max_relative_l2": max((m["relative_l2"] for m in metrics), default=0.0),
        "min_cosine": min((m["cosine"] for m in metrics), default=1.0),
    }
    return backup, after, stats


def find_tensor(reader: GGUFReader, name: str) -> Any:
    for tensor in reader.tensors:
        if tensor.name == name:
            return tensor
    raise KeyError(f"tensor not found: {name}")


def visitor_index_path(path: Path) -> Path:
    return Path(str(path) + ".visitor-index.json")


def load_visitor_index(path: Path) -> dict[str, Any] | None:
    ip = visitor_index_path(path)
    try:
        data = json.loads(ip.read_text())
    except Exception:
        return None
    if data.get("format") == "visitor.index.v1":
        return data
    return None


class CachedTensor:
    def __init__(self, path: Path, entry: dict[str, Any], mode: str):
        self.name = entry["name"]
        self.tensor_type = GGMLQuantizationType[entry["type"]]
        self.n_bytes = int(entry["n_bytes"])
        self.n_elements = int(entry["n_elements"])
        self.data_offset = int(entry["data_offset"])
        dtype_map = {
            GGMLQuantizationType.F16: np.float16,
            GGMLQuantizationType.F32: np.float32,
            GGMLQuantizationType.F64: np.float64,
            GGMLQuantizationType.I8: np.int8,
            GGMLQuantizationType.I16: np.int16,
            GGMLQuantizationType.I32: np.int32,
            GGMLQuantizationType.I64: np.int64,
        }
        dtype = dtype_map.get(self.tensor_type, np.uint8)
        count = int(entry["n_elements"]) if dtype != np.uint8 else self.n_bytes
        raw = np.memmap(path, dtype=dtype, mode=mode, offset=self.data_offset, shape=(count,))
        self.data = raw.reshape(tuple(entry["data_shape"]))


def open_tensor_fast(path: Path, name: str, mode: str) -> tuple[Any, GGUFReader | None]:
    index = load_visitor_index(path)
    entry = (index or {}).get("tensors", {}).get(name)
    if entry:
        return CachedTensor(path, entry, mode), None
    reader = GGUFReader(path, mode)
    return find_tensor(reader, name), reader


def flush_tensor(tensor: Any, reader: GGUFReader | None) -> None:
    if reader is not None:
        reader.data.flush()
    elif hasattr(tensor.data, "flush"):
        tensor.data.flush()


def match_token_list(tokens: list[str], terms: list[str], per_term: int, total_limit: int) -> dict[str, list[dict[str, Any]]]:
    lowered = [(term, term.lower()) for term in terms]
    gathered: dict[str, list[dict[str, Any]]] = {term: [] for term, _ in lowered}
    for i, piece in enumerate(tokens):
        piece_l = piece.lower()
        stripped = piece.lstrip("▁")
        compact = piece_l.replace("▁", " ").strip()
        for term, term_l in lowered:
            needle = term_l.strip()
            score = None
            if stripped == needle:
                score = 0
            elif stripped.lower() == needle or needle == piece_l or needle == compact:
                score = 1
            elif needle in compact:
                score = 2
            if score is not None:
                gathered[term].append({"id": i, "piece": piece, "score": score})
    result: dict[str, list[dict[str, Any]]] = {}
    used: set[int] = set()
    for term, _ in lowered:
        gathered[term].sort(key=lambda x: (x["score"], len(x["piece"]), x["id"]))
        chosen = []
        for item in gathered[term]:
            if item["id"] in used:
                continue
            chosen.append(item)
            used.add(item["id"])
            if len(chosen) >= per_term:
                break
        result[term] = chosen
    flattened = [x["id"] for matches in result.values() for x in matches]
    if len(flattened) > total_limit:
        raise ValueError(f"too many token rows selected ({len(flattened)}), limit is {total_limit}; use narrower terms")
    return result


def token_matches(reader: GGUFReader, terms: list[str], per_term: int, total_limit: int) -> dict[str, list[dict[str, Any]]]:
    field = reader.get_field("tokenizer.ggml.tokens")
    if field is None:
        raise KeyError("tokenizer.ggml.tokens not found")
    return match_token_list([field.contents(i) for i in range(len(field.data))], terms, per_term, total_limit)


def token_matches_fast(path: Path, reader: GGUFReader | None, terms: list[str], per_term: int, total_limit: int) -> dict[str, list[dict[str, Any]]]:
    index = load_visitor_index(path)
    tokens = (index or {}).get("tokens")
    if tokens:
        return match_token_list(tokens, terms, per_term, total_limit)
    if reader is None:
        reader = GGUFReader(path, "r")
    return token_matches(reader, terms, per_term, total_limit)


def cmd_build_index(args: argparse.Namespace) -> None:
    path = Path(args.model)
    reader = GGUFReader(path, "r")
    field = reader.get_field("tokenizer.ggml.tokens")
    if field is None:
        raise KeyError("tokenizer.ggml.tokens not found")
    tensors = {}
    for tensor in reader.tensors:
        tensors[tensor.name] = {
            "name": tensor.name,
            "type": tensor.tensor_type.name,
            "shape": [int(x) for x in tensor.shape],
            "data_shape": [int(x) for x in tensor.data.shape],
            "n_elements": int(tensor.n_elements),
            "n_bytes": int(tensor.n_bytes),
            "data_offset": int(tensor.data_offset),
        }
    data = {
        "format": "visitor.index.v1",
        "model": str(path),
        "created_ns": now_ns(),
        "tokens": [field.contents(i) for i in range(len(field.data))],
        "tensors": tensors,
    }
    out = visitor_index_path(path)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    tmp.replace(out)
    print(json.dumps({"index": str(out), "tokens": len(data["tokens"]), "tensors": len(tensors)}, indent=2))


def pack_mutation(header: dict[str, Any], backup: bytes) -> bytes:
    h = dict(header)
    h["format"] = MUT_MAGIC
    hb = json.dumps(h, separators=(",", ":")).encode()
    return struct.pack("<Q", len(hb)) + hb + zlib.compress(backup, 6)


def unpack_mutation(payload: bytes) -> tuple[dict[str, Any], bytes]:
    n = struct.unpack("<Q", payload[:8])[0]
    header = json.loads(payload[8:8 + n])
    if header.get("format") != MUT_MAGIC:
        raise ValueError("not a visitor mutation payload")
    return header, zlib.decompress(payload[8 + n:])


def execute_row_mutation(
    path: Path,
    tensor: Any,
    reader: GGUFReader | None,
    rows: list[int],
    terms: list[str],
    matches: dict[str, Any],
    alpha: float,
    kind: str,
    initiator: str,
    rationale: str,
    direction: np.ndarray | None = None,
    mutation_meta: dict[str, Any] | None = None,
    operator: str = "direction",
    sparsity: float = 1.0,
    seed: int = 0,
) -> None:
    backup, after, stats = mutate_rows(tensor, rows, alpha, direction, operator, sparsity, seed)
    row_width = len(backup) // len(rows)
    before_sha = sha256(backup)
    after_sha = sha256(after)
    for idx, row in enumerate(rows):
        part = after[idx * row_width:(idx + 1) * row_width]
        dtype = tensor.data.dtype if tensor.data.dtype != np.uint8 else np.uint8
        arr = np.frombuffer(part, dtype=dtype)
        tensor.data[row][:arr.size] = arr
    flush_tensor(tensor, reader)
    mutation_id = uuid.uuid4().hex[:16]
    header = {
        "id": mutation_id,
        "kind": kind,
        "tensor": tensor.name,
        "rows": rows,
        "row_width": row_width,
        "alpha": alpha,
        "terms": terms,
        "matches": matches,
        "sha_before": before_sha,
        "sha_after": after_sha,
        "quantizer": f"{tensor.tensor_type.name.lower()}-row-v1",
        "operator": operator,
        "sparsity": sparsity,
        "seed": seed,
        "numerics": stats,
        "note": "proof-of-plasticity domain bias; not yet semantic knowledge acquisition",
        "initiator": initiator,
        "rationale": rationale,
    }
    if mutation_meta:
        header.update(mutation_meta)
    rec = append_record(path, "mutation", pack_mutation(header, backup))
    print(json.dumps({
        "mutation_id": mutation_id,
        "rows": rows,
        "matches": matches,
        "tensor": tensor.name,
        "alpha": alpha,
        "operator": operator,
        "sparsity": sparsity,
        "seed": seed,
        "sha_before": before_sha,
        "sha_after": after_sha,
        "record": {k: v for k, v in rec.items() if k != "payload"},
        "numerics": {"max_relative_l2": stats["max_relative_l2"], "min_cosine": stats["min_cosine"]},
    }, indent=2))


def cmd_mutate_domain(args: argparse.Namespace) -> None:
    path = Path(args.model)
    tensor, reader = open_tensor_fast(path, args.tensor, "r+")
    terms = args.terms or ["ciberseguridad", "cybersecurity", "phishing", "malware", "firewall", "vulnerabilidad"]
    if args.rows:
        rows = sorted(set(args.rows))
        if len(rows) > args.max_rows:
            raise SystemExit(f"too many explicit rows ({len(rows)}), limit is {args.max_rows}")
        if any(row < 0 or row >= tensor.data.shape[0] for row in rows):
            raise SystemExit("explicit row outside tensor bounds")
        matches = {}
    else:
        matches = token_matches_fast(path, reader, terms, args.per_term, args.max_rows)
        rows = sorted({m["id"] for ms in matches.values() for m in ms})
        if not rows:
            raise SystemExit("no tokenizer rows matched")
    if tensor.tensor_type not in {GGMLQuantizationType.Q6_K, GGMLQuantizationType.Q4_K}:
        raise SystemExit(f"{args.tensor} is {tensor.tensor_type.name}; direct mutation currently supports Q6_K/Q4_K rows")
    execute_row_mutation(
        path, tensor, reader, rows, terms, matches, args.alpha,
        "token_embedding_scale", args.initiator, args.rationale,
        mutation_meta={"domain": args.domain}, operator="scale",
    )


def load_direction_vector(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    return np.asarray(json.loads(path.read_text()), dtype=np.float32)


def cmd_select_direction_rows(args: argparse.Namespace) -> None:
    path = Path(args.model)
    direction = load_direction_vector(Path(args.direction_file)).reshape(-1)
    dnorm = float(np.linalg.norm(direction))
    if dnorm == 0 or not np.isfinite(dnorm):
        raise SystemExit("direction vector is zero or non-finite")
    unit = direction / np.float32(dnorm)
    tensor, reader = open_tensor_fast(path, args.tensor, "r")
    if tensor.tensor_type not in {GGMLQuantizationType.Q6_K, GGMLQuantizationType.Q4_K}:
        raise SystemExit(f"{args.tensor} is {tensor.tensor_type.name}; row selection currently supports Q6_K/Q4_K rows")
    width = tensor.n_elements // tensor.data.shape[0]
    if width != unit.size:
        raise SystemExit(f"direction width mismatch: {unit.size} vs {width}")
    row_indices = list(range(tensor.data.shape[0]))
    if args.sample_size and len(row_indices) > args.sample_size:
        step = len(row_indices) / args.sample_size
        row_indices = sorted({int(i * step) for i in range(args.sample_size)})
    stats = []
    for row_index in row_indices:
        vals = dequantize(np.array(tensor.data[row_index], copy=False).reshape(1, -1), tensor.tensor_type).reshape(-1)
        norm = float(np.linalg.norm(vals))
        cosine = float(np.dot(vals, unit) / (norm or 1.0))
        stats.append({"row": row_index, "cosine": cosine, "norm": norm})
    reverse = args.mode == "aligned"
    stats.sort(key=lambda x: x["cosine"], reverse=reverse)
    rows = stats[:args.count]
    print(json.dumps({
        "tensor": args.tensor,
        "mode": args.mode,
        "row_ids": [x["row"] for x in rows],
        "rows": rows,
    }, indent=2))


def cmd_mutate_direction(args: argparse.Namespace) -> None:
    path = Path(args.model)
    direction = load_direction_vector(Path(args.direction_file)).reshape(-1) if args.direction_file else None
    tensor, reader = open_tensor_fast(path, args.tensor, "r+")
    terms = args.terms or []
    if args.rows:
        rows = sorted(set(args.rows))
        matches = {}
    else:
        matches = token_matches_fast(path, reader, terms, args.per_term, args.max_rows)
        rows = sorted({m["id"] for ms in matches.values() for m in ms})
    if not rows:
        raise SystemExit("no tokenizer rows matched")
    if len(rows) > args.max_rows:
        raise SystemExit(f"too many rows ({len(rows)}), limit is {args.max_rows}")
    if any(row < 0 or row >= tensor.data.shape[0] for row in rows):
        raise SystemExit("row outside tensor bounds")
    if tensor.tensor_type not in {GGMLQuantizationType.Q6_K, GGMLQuantizationType.Q4_K}:
        raise SystemExit(f"{args.tensor} is {tensor.tensor_type.name}; direct mutation currently supports Q6_K/Q4_K rows")
    meta = {
        "direction_sha256": sha256(direction.tobytes()) if direction is not None else None,
        "direction_norm": float(np.linalg.norm(direction)) if direction is not None else None,
        "direction_source": args.direction_source,
        "domain": args.domain,
    }
    if ".attn_v.weight" in args.tensor:
        kind = "attention_value_direction"
    elif args.tensor == "token_embd.weight":
        kind = "token_embedding_direction"
    else:
        kind = "tensor_row_mutation"
    execute_row_mutation(
        path, tensor, reader, rows, terms, matches, args.alpha,
        kind, args.initiator, args.rationale,
        direction=direction, mutation_meta=meta,
        operator=args.operator, sparsity=args.sparsity, seed=args.seed,
    )


def cmd_rollback(args: argparse.Namespace) -> None:
    path = Path(args.model)
    records = iter_records(path, {"mutation", "rollback", "vstrx-mutation", "vstrx-prune"})
    mutation_records = []
    for rec in records:
        if not rec["payload"]:
            continue
        if rec["type"] == "mutation":
            header, backup = unpack_mutation(rec["payload"])
        elif rec["type"] == "vstrx-mutation":
            header = json.loads(rec["payload"])
            backup = np.frombuffer(base64.b64decode(header["backup_b64"]), dtype=np.uint8)
        else:
            continue
        mutation_records.append((rec["index"], header, backup, rec["type"]))
    if args.id:
        selected = [item for item in mutation_records if item[1]["id"] == args.id]
    else:
        selected = mutation_records[-1:] if mutation_records else []
    if not selected:
        raise SystemExit("matching mutation not found")
    index, header, backup, record_type = selected[-1]
    selected_pos = mutation_records.index(selected[-1])
    rowset = set(header["rows"])
    conflicts = []
    for later_index, later_header, _, _ in mutation_records[selected_pos + 1:]:
        if later_header["tensor"] == header["tensor"] and rowset.intersection(later_header["rows"]):
            conflicts.append({"index": later_index, "id": later_header["id"], "overlap": sorted(rowset.intersection(later_header["rows"]))})
    if conflicts:
        raise SystemExit("rollback would overwrite later overlapping mutations; roll back later mutations first: " + json.dumps(conflicts))
    tensor, reader = open_tensor_fast(path, header["tensor"], "r+")
    rows = header["rows"]
    width = int(header["row_width"])
    if len(backup) != len(rows) * width:
        raise ValueError("backup length mismatch")
    for i, row in enumerate(rows):
        arr = np.frombuffer(backup[i * width:(i + 1) * width], dtype=tensor.data.dtype)
        tensor.data[row][:arr.size] = arr
    flush_tensor(tensor, reader)
    restored = b"".join(np.array(tensor.data[row], copy=True).tobytes() for row in rows)
    verified = sha256(restored) == header["sha_before"]
    rb = {
        "rolled_back_mutation": header["id"],
        "mutation_record_index": index,
        "tensor": header["tensor"],
        "rows": rows,
        "restored_sha256": sha256(restored),
        "exact_restore_verified": verified,
    }
    if record_type == "vstrx-mutation":
        rb["format"] = "vstrx.prune.v0"
        rb["mutation_id"] = header["id"]
        rb["initiator"] = "manual-rollback"
        rec = append_record(path, "vstrx-prune", json.dumps(rb).encode())
    else:
        rec = append_record(path, "rollback", json.dumps(rb).encode())
    print(json.dumps({"rolled_back": header["id"], "record": rec}, indent=2))


def cmd_verify_mutation(args: argparse.Namespace) -> None:
    path = Path(args.model)
    found = None
    for rec in iter_records(path, {"mutation", "vstrx-mutation"}):
        if not rec["payload"]:
            continue
        if rec["type"] == "mutation":
            header, _ = unpack_mutation(rec["payload"])
        else:
            header = json.loads(rec["payload"])
        if args.id is None or header["id"] == args.id:
            found = header
    if found is None:
        raise SystemExit("matching mutation not found")
    tensor, reader = open_tensor_fast(path, found["tensor"], "r")
    rows = found["rows"]
    current = b"".join(np.array(tensor.data[row], copy=True).tobytes() for row in rows)
    digest = sha256(current)
    print(json.dumps({
        "mutation_id": found["id"],
        "current_sha256": digest,
        "matches_mutated_state": digest == found["sha_after"],
        "matches_original_state": digest == found["sha_before"],
        "expected_mutated": found["sha_after"],
        "expected_original": found["sha_before"],
    }, indent=2))


GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def fast_gguf_info(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        header = f.read(24)
        if len(header) != 24 or header[:4] != b"GGUF":
            raise ValueError("not a GGUF checkpoint")
        version, tensor_count, kv_count = struct.unpack("<IQQ", header[4:24])
        values: dict[str, Any] = {}
        for _ in range(kv_count):
            key_len_raw = f.read(8)
            if len(key_len_raw) != 8:
                raise ValueError("truncated GGUF metadata")
            key_len = struct.unpack("<Q", key_len_raw)[0]
            if key_len > 1024 * 1024:
                raise ValueError("invalid GGUF metadata key length")
            key = f.read(key_len).decode("utf-8", "replace")
            value_type_raw = f.read(4)
            if len(value_type_raw) != 4:
                raise ValueError("truncated GGUF metadata value")
            value_type = struct.unpack("<I", value_type_raw)[0]

            def read_string() -> str:
                raw_len = f.read(8)
                if len(raw_len) != 8:
                    raise ValueError("truncated GGUF string")
                size = struct.unpack("<Q", raw_len)[0]
                if size > 1024 * 1024 * 1024:
                    raise ValueError("invalid GGUF string length")
                return f.read(size).decode("utf-8", "replace")

            def skip_string() -> None:
                raw_len = f.read(8)
                if len(raw_len) != 8:
                    raise ValueError("truncated GGUF string")
                size = struct.unpack("<Q", raw_len)[0]
                if size > 1024 * 1024 * 1024:
                    raise ValueError("invalid GGUF string length")
                f.seek(size, 1)

            if value_type == 8:
                value = read_string()
                if key in {"general.architecture", "general.name"}:
                    values[key] = value
            elif value_type == 9:
                subtype_raw = f.read(12)
                if len(subtype_raw) != 12:
                    raise ValueError("truncated GGUF array header")
                subtype, count = struct.unpack("<IQ", subtype_raw)
                if count > 1024 * 1024 * 1024:
                    raise ValueError("invalid GGUF array length")
                if subtype == 8:
                    for _item in range(count):
                        skip_string()
                else:
                    size = GGUF_VALUE_SIZES.get(subtype)
                    if size is None:
                        raise ValueError(f"unknown GGUF array subtype {subtype}")
                    f.seek(size * count, 1)
            else:
                size = GGUF_VALUE_SIZES.get(value_type)
                if size is None:
                    raise ValueError(f"unknown GGUF metadata type {value_type}")
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("truncated GGUF scalar metadata")
                if key in {"general.architecture", "general.name"}:
                    values[key] = data.hex()
        return {
            "version": version,
            "tensor_count": int(tensor_count),
            "metadata_fields": int(kv_count),
            "architecture": values.get("general.architecture"),
            "name": values.get("general.name"),
        }


def cmd_inspect(args: argparse.Namespace) -> None:
    path = Path(args.model)
    info = fast_gguf_info(path)
    records = read_footer(path)
    print(json.dumps({
        "file_bytes": path.stat().st_size,
        "architecture": info.get("architecture"),
        "name": info.get("name"),
        "tensors": info["tensor_count"],
        "metadata_fields": info["metadata_fields"],
        "visitor_records": records[1] if records else 0,
        "visitor_section_start": records[0] if records else None,
    }, indent=2))


def run_llama(args: argparse.Namespace) -> subprocess.CompletedProcess[str]:
    cmd = [
        args.llama_cli,
        "-m", args.model,
        "-p", args.prompt,
        "-n", str(args.tokens),
        "-c", str(args.ctx),
        "-t", str(args.threads),
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
        "--no-show-timings",
        "--seed", str(args.seed),
        "--temp", "0",
        "--no-warmup",
    ]
    return subprocess.run(cmd, text=True, capture_output=True, timeout=args.timeout)


def cmd_verify_load(args: argparse.Namespace) -> None:
    cp = run_llama(args)
    output = (cp.stdout + "\n" + cp.stderr).strip()
    print(json.dumps({
        "exit_code": cp.returncode,
        "loaded_and_generated": cp.returncode == 0,
        "tail": output[-2000:],
    }, indent=2))


def cmd_measure_next(args: argparse.Namespace) -> None:
    import urllib.request
    body = json.dumps({
        "prompt": args.prompt,
        "n_predict": 1,
        "n_probs": args.n_probs,
        "temperature": 0,
        "seed": args.seed,
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(
        args.endpoint.rstrip("/") + "/completion",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as response:
        data = json.load(response)
    tops = data["completion_probabilities"][0]["top_logprobs"]
    hit = None
    for index, item in enumerate(tops):
        if item["id"] == args.token_id:
            hit = {"rank": index + 1, "id": item["id"], "token": item["token"], "logprob": item["logprob"]}
            break
    print(json.dumps({
        "prompt": args.prompt,
        "target": hit,
        "top": [{"rank": i + 1, "id": x["id"], "token": x["token"], "logprob": x["logprob"]} for i, x in enumerate(tops[:args.top])],
    }, indent=2, ensure_ascii=False))


def cmd_extract_metadata_terms(args: argparse.Namespace) -> None:
    path = Path(args.model)
    matches = token_matches_fast(path, None, args.terms, args.per_term, args.max_rows)
    print(json.dumps(matches, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="visitor", description="Visitor GGUF mutation prototype")
    sub = p.add_subparsers(dest="cmd", required=True)

    x = sub.add_parser("inspect")
    x.add_argument("model")
    x.set_defaults(fn=cmd_inspect)

    x = sub.add_parser("inject")
    x.add_argument("model")
    x.set_defaults(fn=cmd_inject)

    x = sub.add_parser("install-vstrx")
    x.add_argument("model")
    x.set_defaults(fn=cmd_install_vstrx)

    x = sub.add_parser("journal")
    x.add_argument("model")
    x.set_defaults(fn=cmd_journal)

    x = sub.add_parser("build-index")
    x.add_argument("model")
    x.set_defaults(fn=cmd_build_index)

    x = sub.add_parser("terms")
    x.add_argument("model")
    x.add_argument("--terms", nargs="+", required=True)
    x.add_argument("--per-term", type=int, default=4)
    x.add_argument("--max-rows", type=int, default=24)
    x.set_defaults(fn=cmd_extract_metadata_terms)

    x = sub.add_parser("mutate-domain")
    x.add_argument("model")
    x.add_argument("--tensor", default="token_embd.weight")
    x.add_argument("--terms", nargs="+")
    x.add_argument("--rows", nargs="+", type=int)
    x.add_argument("--alpha", type=float, default=0.05)
    x.add_argument("--per-term", type=int, default=3)
    x.add_argument("--max-rows", type=int, default=24)
    x.add_argument("--initiator", default="manual")
    x.add_argument("--rationale", default="")
    x.add_argument("--domain", default="")
    x.set_defaults(fn=cmd_mutate_domain)

    x = sub.add_parser("select-direction-rows")
    x.add_argument("model")
    x.add_argument("--tensor", required=True)
    x.add_argument("--direction-file", required=True)
    x.add_argument("--count", type=int, default=8)
    x.add_argument("--sample-size", type=int, default=0)
    x.add_argument("--mode", choices=["headroom", "aligned"], default="headroom")
    x.set_defaults(fn=cmd_select_direction_rows)

    x = sub.add_parser("mutate-direction")
    x.add_argument("model")
    x.add_argument("--tensor", default="token_embd.weight")
    x.add_argument("--terms", nargs="+")
    x.add_argument("--rows", nargs="+", type=int)
    x.add_argument("--alpha", type=float, default=0.08)
    x.add_argument("--per-term", type=int, default=3)
    x.add_argument("--max-rows", type=int, default=24)
    x.add_argument("--direction-file")
    x.add_argument("--direction-source", default="")
    x.add_argument("--operator", choices=["direction", "sparse-direction", "direction-ablate", "sparse-direction-ablate", "noise", "sparse-noise", "scale", "ablate"], default="direction")
    x.add_argument("--sparsity", type=float, default=1.0)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--initiator", default="manual")
    x.add_argument("--rationale", default="")
    x.add_argument("--domain", default="")
    x.set_defaults(fn=cmd_mutate_direction)

    x = sub.add_parser("rollback")
    x.add_argument("model")
    x.add_argument("--id")
    x.set_defaults(fn=cmd_rollback)

    x = sub.add_parser("verify-mutation")
    x.add_argument("model")
    x.add_argument("--id")
    x.set_defaults(fn=cmd_verify_mutation)

    x = sub.add_parser("verify-load")
    x.add_argument("model")
    x.add_argument("--llama-cli", default=os.environ.get("LLAMA_CLI", "llama-cli"))
    x.add_argument("--prompt", default="What is phishing? Answer in one sentence.")
    x.add_argument("--tokens", type=int, default=16)
    x.add_argument("--ctx", type=int, default=2048)
    x.add_argument("--threads", type=int, default=8)
    x.add_argument("--seed", type=int, default=1)
    x.add_argument("--timeout", type=int, default=180)
    x.set_defaults(fn=cmd_verify_load)

    x = sub.add_parser("measure-next")
    x.add_argument("--endpoint", default="http://localhost:8899")
    x.add_argument("--prompt", default="When attackers impersonate trusted entities to steal passwords, the attack is called")
    x.add_argument("--token-id", type=int, default=112625)
    x.add_argument("--n-probs", type=int, default=100)
    x.add_argument("--top", type=int, default=10)
    x.add_argument("--seed", type=int, default=1)
    x.add_argument("--timeout", type=int, default=120)
    x.set_defaults(fn=cmd_measure_next)

    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.fn(args)
    except Exception as e:
        raise SystemExit(f"visitor error: {e}") from e


if __name__ == "__main__":
    main()
