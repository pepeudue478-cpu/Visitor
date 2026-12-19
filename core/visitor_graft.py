#!/usr/bin/env python3
"""Install the model-carried VSTRX runtime graft into a dynamic llama.cpp runtime."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visitor

GRAFT_TYPE = "vstrxrt-x64"
SHIM_NAME = "libllama-vstrx.so"
BACKUP_NAME = "libllama-original.so"
LOADER_NAMES = ("libllama.so.1", "libllama.so.0", "libllama.so")


def latest_graft_payload(model: Path) -> bytes:
    records = visitor.iter_records(model, {GRAFT_TYPE})
    rec = next((r for r in reversed(records) if r["type"] == GRAFT_TYPE), None)
    if rec is None:
        raise ValueError(f"model does not contain {GRAFT_TYPE}")
    return rec["payload"]


def extract_payload(payload: bytes, out_dir: Path) -> Path:
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = set(z.namelist())
        if SHIM_NAME not in names or "manifest.json" not in names:
            raise ValueError("invalid runtime graft archive")
        z.extract(SHIM_NAME, out_dir)
        z.extract("manifest.json", out_dir)
    return out_dir / SHIM_NAME


def readelf_dynamic(path: Path) -> str:
    return subprocess.check_output(["readelf", "-d", str(path)], text=True, errors="replace")


def dynamic_needed(path: Path) -> list[str]:
    return re.findall(r"\(NEEDED\).*\[([^\]]+)\]", readelf_dynamic(path))


def dynamic_soname(path: Path) -> str | None:
    match = re.search(r"\(SONAME\).*\[([^\]]+)\]", readelf_dynamic(path))
    return match.group(1) if match else None


def real_name_for(loader_name: str) -> str:
    return loader_name.replace("libllama", "libllamz", 1)


def is_grafted(path: Path) -> bool:
    try:
        dyn = readelf_dynamic(path)
    except Exception:
        return False
    return "Shared library: [libllamz" in dyn and "Library soname: [libllama" in dyn


def find_llama_target(bin_dir: Path) -> dict[str, str]:
    for loader in LOADER_NAMES:
        link = bin_dir / loader
        if link.exists() or link.is_symlink():
            target = link.resolve()
            if target.exists() and target.name != BACKUP_NAME:
                return {"library": str(target), "loader_name": loader, "real_name": real_name_for(loader)}
    for version in ("1", "0"):
        matches = sorted(
            p for p in bin_dir.glob(f"libllama.so.{version}.*")
            if p.name != BACKUP_NAME and not p.name.startswith("libllamz")
        )
        if matches:
            loader = f"libllama.so.{version}"
            return {"library": str(matches[-1]), "loader_name": loader, "real_name": real_name_for(loader)}
    raise FileNotFoundError("libllama.so not found in runtime directory")


def find_llama_lib(bin_dir: Path) -> Path:
    return Path(find_llama_target(bin_dir)["library"])


def patch_real_soname(path: Path, loader_name: str, real_name: str) -> None:
    data = bytearray(path.read_bytes())
    old = loader_name.encode()
    new = real_name.encode()
    if len(old) != len(new):
        raise AssertionError("SONAME replacement length mismatch")

    def fallback_patch() -> None:
        count = data.count(old)
        if count != 1:
            raise ValueError(f"refusing ambiguous SONAME patch: found {count} occurrences")
        data[data.find(old):data.find(old) + len(old)] = new
        path.write_bytes(data)

    try:
        if data[:5] != b"\x7fELF\x02" or data[5] != 1:
            raise ValueError("not a 64-bit little-endian ELF")
        import struct
        e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
        e_shentsize = struct.unpack_from("<H", data, 0x3A)[0]
        e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
        e_shstrndx = struct.unpack_from("<H", data, 0x3E)[0]
        sections = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh = struct.unpack_from("<IIQQQQIIQQ", data, off)
            sections.append({
                "name_off": sh[0], "type": sh[1], "offset": sh[4], "size": sh[5], "entsize": sh[9],
            })
        shstr = sections[e_shstrndx]
        names = bytes(data[shstr["offset"]:shstr["offset"] + shstr["size"]])
        for sec in sections:
            end = names.find(b"\0", sec["name_off"])
            sec["name"] = names[sec["name_off"]:end].decode("ascii", "replace")
        dynamic = next(s for s in sections if s.get("name") == ".dynamic")
        dynstr = next(s for s in sections if s.get("name") == ".dynstr")
        soname_off = None
        ent = dynamic["entsize"] or 16
        for off in range(dynamic["offset"], dynamic["offset"] + dynamic["size"], ent):
            tag, val = struct.unpack_from("<qQ", data, off)
            if tag == 14:
                soname_off = val
                break
        if soname_off is None:
            path.write_bytes(data)
            return
        pos = dynstr["offset"] + soname_off
        if bytes(data[pos:pos + len(new) + 1]) == new + b"\0":
            return
        if bytes(data[pos:pos + len(old) + 1]) != old + b"\0":
            path.write_bytes(data)
            return
        data[pos:pos + len(old)] = new
        path.write_bytes(data)
    except Exception as exc:
        if isinstance(exc, (KeyError, StopIteration)):
            fallback_patch()
        elif "ELF" in str(exc) or "DT_SONAME" in str(exc):
            raise
        else:
            fallback_patch()


def verify_shim(shim: Path) -> None:
    dyn = readelf_dynamic(shim)
    if "Library soname: [libllama.so.1]" not in dyn:
        raise ValueError("runtime graft does not export the canonical libllama ABI")
    if "Shared library: [libllamz.so.1]" not in dyn:
        raise ValueError("runtime graft does not depend on the canonical real libllama")


def patch_cstring(data: bytearray, old: str, new: str) -> None:
    old_b = old.encode()
    new_b = new.encode()
    if len(new_b) > len(old_b):
        raise ValueError(f"ELF replacement too long: {new}")
    needle = old_b + b"\0"
    count = data.count(needle)
    if count != 1:
        raise ValueError(f"refusing ambiguous ELF string patch for {old}: {count} occurrences")
    pos = data.find(needle)
    data[pos:pos + len(old_b) + 1] = new_b.ljust(len(old_b) + 1, b"\0")


def adapt_shim(shim: Path, out: Path, loader_name: str, real_name: str, ggml_name: str, ggml_base_name: str) -> None:
    data = bytearray(shim.read_bytes())
    for old, new in (
        ("libllama.so.1", loader_name),
        ("libllamz.so.1", real_name),
    ):
        patch_cstring(data, old, new)
    out.write_bytes(data)


def discover_runtime_dirs() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()

    def add(path: Path, source: str) -> None:
        try:
            resolved = path.resolve()
        except Exception:
            return
        if resolved in seen or not resolved.is_dir():
            return
        try:
            target = find_llama_target(resolved)
            lib = Path(target["library"])
        except Exception:
            return
        seen.add(resolved)
        found.append({
            "bin_dir": str(resolved),
            "library": str(lib),
            "loader": target["loader_name"],
            "source": source,
            "grafted": is_grafted(lib),
        })

    project_root = Path(__file__).resolve().parents[1]
    add(project_root / "runtime" / "llama-bin", "bundled-runtime")

    lmstudio_roots = (
        Path.home() / ".lmstudio" / "extensions" / "backends",
        Path.home() / ".cache" / "lm-studio" / "extensions" / "backends",
    )
    for lmstudio in lmstudio_roots:
        if lmstudio.exists():
            for child in sorted(lmstudio.iterdir()):
                if child.is_dir() and child.name.startswith("llama.cpp"):
                    add(child, "lmstudio-backend")

    for child in sorted(project_root.glob("llama-*-build/bin")):
        add(child, "project-build")

    for exe_name in ("llama-cli", "llama-server"): 
        exe = shutil.which(exe_name)
        if exe:
            add(Path(exe).resolve().parent, f"PATH:{exe_name}")

    local_bins = (
        Path("/usr/local/bin"),
        Path("/usr/bin"),
    )
    for bin_dir in local_bins:
        if (bin_dir / "llama-cli").exists() or (bin_dir / "llama-server").exists():
            add(bin_dir, "system")

    return found


def cmd_discover(args: argparse.Namespace) -> None:
    print(json.dumps({"runtimes": discover_runtime_dirs()}, indent=2))


def cmd_extract(args: argparse.Namespace) -> None:
    model = Path(args.model).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shim = extract_payload(latest_graft_payload(model), out)
    print(json.dumps({"shim": str(shim), "bytes": shim.stat().st_size}, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    bin_dir = Path(args.bin_dir).resolve()
    try:
        target = find_llama_target(bin_dir)
        lib = Path(target["library"])
        state = {
            "bin_dir": str(bin_dir),
            "library": str(lib),
            "loader": target["loader_name"],
            "soname": dynamic_soname(lib),
            "grafted": is_grafted(lib),
            "backup": (bin_dir / BACKUP_NAME).exists(),
            "real_soname_library": (bin_dir / target["real_name"]).exists(),
        }
    except Exception as exc:
        state = {"bin_dir": str(bin_dir), "error": str(exc), "grafted": False}
    print(json.dumps(state, indent=2))


def cmd_install(args: argparse.Namespace) -> None:
    model = Path(args.model).resolve()
    bin_dir = Path(args.bin_dir).resolve()
    target = find_llama_target(bin_dir)
    lib = Path(target["library"])
    loader_name = target["loader_name"]
    real_name = target["real_name"]
    backup = bin_dir / BACKUP_NAME
    real = bin_dir / real_name

    if is_grafted(lib) and not args.force:
        print(json.dumps({"status": "already-installed", "library": str(lib)}, indent=2))
        return
    if is_grafted(lib) and not backup.exists():
        raise ValueError("library is grafted but the original backup is missing")

    if not backup.exists():
        shutil.copy2(lib, backup)
    shutil.copy2(backup, real)
    patch_real_soname(real, loader_name, real_name)
    needed = dynamic_needed(backup)
    ggml_name = next((x for x in needed if x.startswith("libggml.so")), "libggml.so.1")
    ggml_base_name = next((x for x in needed if x.startswith("libggml-base")), "libggml-base.so.1")

    validation: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="vstrx-graft-") as td:
            shim = extract_payload(latest_graft_payload(model), Path(td))
            verify_shim(shim)
            tmp_out = lib.with_name(lib.name + ".tmp")
            adapt_shim(shim, tmp_out, loader_name, real_name, ggml_name, ggml_base_name)
            tmp_out.chmod(0o755)
            os.replace(tmp_out, lib)

        cp = subprocess.run(["ldd", str(lib)], text=True, capture_output=True, timeout=10)
        validation.append((cp.stdout + cp.stderr).strip())
        if cp.returncode != 0 or "not found" in cp.stdout + cp.stderr:
            raise RuntimeError("grafted library has unresolved dynamic dependencies")
        for exe_name in ("llama-cli", "llama-server"):
            exe = bin_dir / exe_name
            if exe.exists() and os.access(exe, os.X_OK):
                cp = subprocess.run([str(exe), "--version"], text=True, capture_output=True, timeout=10)
                validation.append((cp.stdout + cp.stderr).strip()[:400])
                if cp.returncode != 0:
                    detail = (cp.stdout + cp.stderr).strip()[:500]
                    raise RuntimeError(f"{exe_name} failed after graft installation: {detail}")
    except Exception:
        if backup.exists():
            shutil.copy2(backup, lib)
        raise

    print(json.dumps({
        "status": "installed",
        "library": str(lib),
        "backup": str(backup),
        "real_library": str(real),
        "loader": loader_name,
        "model_record": GRAFT_TYPE,
        "validated": bool(validation),
    }, indent=2))


def cmd_restore(args: argparse.Namespace) -> None:
    bin_dir = Path(args.bin_dir).resolve()
    target = find_llama_target(bin_dir)
    lib = Path(target["library"])
    backup = bin_dir / BACKUP_NAME
    if not backup.exists():
        raise FileNotFoundError("original libllama backup not found")
    shutil.copy2(backup, lib)
    backup.unlink()
    real = bin_dir / target["real_name"]
    if real.exists():
        real.unlink()
    print(json.dumps({"status": "restored", "library": str(lib)}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)

    x = sub.add_parser("discover")
    x.set_defaults(fn=cmd_discover)

    x = sub.add_parser("extract")
    x.add_argument("model")
    x.add_argument("out")
    x.set_defaults(fn=cmd_extract)

    x = sub.add_parser("install")
    x.add_argument("model")
    x.add_argument("--bin-dir", required=True)
    x.add_argument("--force", action="store_true")
    x.set_defaults(fn=cmd_install)

    x = sub.add_parser("status")
    x.add_argument("--bin-dir", required=True)
    x.set_defaults(fn=cmd_status)

    x = sub.add_parser("restore")
    x.add_argument("--bin-dir", required=True)
    x.set_defaults(fn=cmd_restore)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
