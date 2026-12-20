# Architecture

Visitor adds a plasticity layer beside a normal GGUF model. The base architecture is not converted and the model remains loadable by ordinary GGUF readers.

## Artifact records

An injected artifact contains appended records:

| Record | Purpose |
| --- | --- |
| `vstrx` | Plasticity controller: planner policy, mutation bounds, tokenizer rules, and safety limits. |
| `vstrxrt-x64` | Linux x86_64 runtime compatibility payload. |
| `vstrx-mutation` | Append-only mutation ledger with IDs, tensor rows, domains, hashes, and verification data. |
| `vstrx-interest` | Fixed-capacity persistent interest memory used for implicit adaptation. |
| `vstrx-prune` | Audit record for inactive synaptic adaptations removed from active use. |
| `vstrx-structure` | Structural plasticity record for feed-forward growth or physical pruning. |
| `vstrx-wiring` | Semantic initialization record for newly grown feed-forward neurons. |
| `vstrx-consolid` | Audit record for use-dependent strengthening of grown-neuron output synapses. |
| `vstrx-repair` | Audit record for automatic damping after cyclic low-entropy generation is detected. |
| `vstrx-calib` | Neutral-probe validation record for grown-neuron wiring or rejected consolidation. |

The GGUF itself remains passive. A compatible runtime must activate the embedded payload.

## Runtime graft

Current activation uses ELF dynamic-symbol interposition on dynamically linked llama.cpp runtimes. The installer preserves the original `libllama` under a `libllamz` name and installs the model-carried compatibility library as the visible `libllama`.

The graft:

- forwards ordinary llama.cpp calls to the original library;
- observes formatted user turns and end-of-generation events;
- detects the public ABI layout before marshaling by-value structs;
- resolves symbols it does not implement through the real runtime;
- avoids direct `libggml`/`libggml-base` dependencies so renamed ggml libraries still resolve.

This is an explicit, restorable filesystem graft. It is not a daemon, an application plugin, or an autostart mechanism.

## Plasticity window

After a response completes, the embedded controller can:

1. inspect the latest user turn;
2. update fixed-capacity interest memory and the persistent inactivity clock;
3. refresh active mutation state from the embedded ledger under the cross-process model lock;
4. prune inactive adaptations newest-first before attempting new plasticity, skipping an older adaptation while a newer active mutation overlaps any of its rows;
5. reverse the latest grouped mutation operation byte-exactly when the user explicitly asks to undo, revert, or roll back that adaptation;
6. ask the model for a strict JSON mutation decision or use the deterministic implicit/explicit gates;
7. resolve candidate terms against tokenizer rows, including folded Latin accents, a small cross-lingual lexicon, and compositional subword grounding when no exact row exists;
8. apply a bounded, type-aware quantized mutation, reduced in strength for compositional fallback grounding;
9. grow or physically prune feed-forward neurons when structural thresholds are reached, retaining growth while its triggering interest terms remain in use;
10. initialize grown neurons with centroid-decorrelated token-embedding gate directions, a centroid common-mode up-projection carrier, and very small output synapses oriented by token embeddings, storing neutral baseline probe behavior in the wiring record;
11. on the first reload after structural growth, validate the wired neurons in a fresh probe model, dampen or neutralize their output synapses when neutral behavior collapses, leaks the target domain into unrelated probes, becomes newly repetitive, or diverges sharply from the stored baseline;
12. strengthen output synapses in bounded steps when triggering interests are used again, rejecting and byte-restoring a consolidation step when the same neutral-probe validation fails;
13. dampen grown-neuron output synapses automatically when cyclic low-entropy generation is detected and the user did not ask for repetition;
14. append verification records or roll back.

The validated mechanism is narrow, domain-directed plasticity. It includes shape-preserving synaptic mutation plus mechanical feed-forward growth, semantic initialization of grown neurons, neutral-probe calibration, bounded use-dependent consolidation, cyclic-generation repair, automatic inactivity pruning, and interest-driven recreation. It is not yet proof of generalized learning or useful emergent representations in newly created neurons.

Shape-preserving row mutations can become visible in a running CPU mmap runtime. Structural growth and pruning replace the checkpoint atomically; the already running process keeps the old mapped inode and must reload the model before it uses the new shape. Visitor therefore blocks further plasticity in that process after a structural rewrite instead of mixing two model shapes.

## Source layout

| Path | Role |
| --- | --- |
| `apps/tui` | TypeScript/React terminal injector prototype built with Ink. |
| `core` | GGUF injector and runtime-graft installer. |
| `runtime` | `libllama` compatibility shim source and build script. |
| `patches` | llama.cpp source patch for the compatible development integration. |
| `lab` | Research instrumentation, evaluation, evolution, and earlier web/runtime prototypes. |
| `validation` | Structured proof records from the current validation artifact. |
| `docs` | Protocol, architecture, security, and release audit notes. |

Model weights, generated GGUF artifacts, benchmark fixtures, runtime binaries, and local experiment state are intentionally not committed.
