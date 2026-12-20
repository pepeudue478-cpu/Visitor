# Release audit

Audit performed on the private release candidate at commit `466a0c9` (2026-12-19), before publication.

## Repository hygiene

| Check | Result |
| --- | --- |
| Credentials, API keys, tokens in tracked files | None found. The only `token` matches are llama.cpp type/function names (`llama_token`, `llama_tokenize`). |
| Outbound endpoints in product code | None. The only URLs are localhost loopback, documentation references, or vendored-library example strings. The installer downloads exactly two pinned upstream artifacts: the llama.cpp source archive (pinned commit + sha256) and the Node.js runtime tarball (pinned version + sha256), both verified before use. |
| Absolute developer paths in product code | None. The only `/tmp` reference is the installer's own `mktemp` workdir, which is deleted after the build. |
| Model weights (`.gguf`) tracked in git | None. Test models live outside the repository. |
| Compiled binaries tracked in git | None. `runtime/libllama-vstrx.so` is built locally by the installer and is git-ignored. |
| Hidden benchmark fixtures | Not tracked; `benchmarks/hidden.json` never ships. |
| Local logs, databases, experiment state | Git-ignored; not part of the public tree. |

## Authorship

All commits on `main` are authored and committed as `Juan Lorenzini <juanlorenzini155@gmail.com>`. One historical commit in the initial import used the earlier account identity of the same owner. No assistant identity appears in git authorship or in commit messages.

## Runtime footprint

| Property | Status |
| --- | --- |
| Persistent daemon or autostart | None. Visitor runs inside the inference process only. |
| Files outside the model artifact after graft restore | None. `restore` removes the shim, the real-library copy, and backup artifacts. |
| Runtime data appended to the GGUF | `vstrx`, `vstrxrt-x64`, `vstrx-interest`, `vstrx-mutation`, `vstrx-structure`, `vstrx-calib` records, appended inside the artifact itself. |
| Installer residue | The build workdir `/tmp/visitor-build.*` is removed; only the install prefix and the `vh-cli` launcher remain. |

## Security notes

- The `vstrxrt-x64` payload is native x86-64 code embedded in the artifact. Installing a graft from a third-party artifact executes that code; users must only graft artifacts they created or trust. The TUI displays this warning on models that already carry Visitor records. Signed payload provenance is on the roadmap (see `docs/SECURITY.md`).
- Graft install validates the shim with `ldd` and an execution smoke test, and rolls back automatically on failure.
- Plasticity writes are serialized with `flock` across processes and are transactional: failed probes roll back to pre-mutation bytes.
- Concurrent server slots that make user-turn attribution ambiguous cause plasticity to be skipped rather than risking a cross-request write.

## Platform support

| Platform | Status |
| --- | --- |
| Linux x86-64, dynamically linked llama.cpp | Supported and validated (bundled runtime, system llama.cpp, real LM Studio 2.89.0 backend). |
| Linux arm64 | Installer supports node bootstrap and build; runtime activation is untested on real hardware. |
| Windows | Unsupported: activation relies on ELF dynamic-symbol interposition. |
| Statically linked binaries | Unsupported: there is no dynamic symbol table to interpose. |

## Validated architectures

`gemma3` (Gemma 3 1B), `llama` (Llama 3.2 1B, SmolLM2 135M), `qwen2` (Qwen2.5 0.5B). Other architectures load as ordinary models but plasticity is unvalidated.

## Known limitations

- Structural growth/pruning atomically replaces the checkpoint and requires a model reload to take effect.
- Load-time probe calibration adds startup latency on grafted first run.
- GPU backends and copy-accelerated buffers are excluded from plasticity probes (`use_extra_bufts=false`, CPU tensors); live plasticity under GPU inference is unvalidated.
- Small base models can produce incoherent text regardless of Visitor; validation compares pre/post behavior rather than absolute output quality.
- The closed pull request #1 in the GitHub web UI was authored by the integration bot account before the repository was cleaned; GitHub does not allow deleting pull requests. Recreating the repository would remove it but is destructive and is left to the owner's decision.

## Test evidence

Machine-verified evidence is recorded in `validation/plasticity-lifecycle-proof.json` (48 capability entries), covering: explicit and implicit adaptation, interest memory, pruning/regrowth, rollback byte equality, structural growth with semantic wiring, cross-process locking, concurrent-slot safety, raw completion activation, alternate chat templates, the real LM Studio backend, the TUI end-to-end flow, and clean-environment installer reproducibility.
