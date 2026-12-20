<h1 align="center">Visitor</h1>

<p align="center">
  <strong>Self-modifying local models, embedded in a single GGUF artifact.</strong><br />
  <em>The model proposes. The runtime verifies. The evidence decides.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-research%20preview-10B981?style=flat-square" alt="Research preview" />
  <img src="https://img.shields.io/badge/container-GGUF-2563EB?style=flat-square" alt="GGUF" />
  <img src="https://img.shields.io/badge/runtime-llama.cpp-111827?style=flat-square" alt="llama.cpp" />
  <img src="https://img.shields.io/badge/platform-linux%20x86__64-F97316?style=flat-square&logo=linux&logoColor=white" alt="Linux x86_64" />
  <img src="https://img.shields.io/badge/license-MIT-64748B?style=flat-square" alt="MIT license" />
</p>

<p align="center">
  <a href="#what-visitor-is">Overview</a> ·
  <a href="#what-has-been-demonstrated">Evidence</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#compatibility">Compatibility</a> ·
  <a href="#security-boundaries">Security</a> ·
  <a href="#linux-installation">Install</a> ·
  <a href="#using-a-visitor-model">Usage</a> ·
  <a href="docs/EXPERIMENT_PROTOCOL.md">Experiment protocol</a>
</p>

---

> **Research software.** Visitor modifies real model weights. It is not a general-intelligence system, not a training replacement, and not a safe experiment to run on the only copy of a model. Keep the original artifact. Read the security and limitations sections before using it.

## What Visitor is

Visitor is an experimental meta-architecture for local language models. It embeds a small plasticity controller and runtime payload inside a GGUF file, then lets a compatible llama.cpp runtime activate that payload while the model is being used.

The base model architecture is not converted or replaced. Its tensors, tokenizer, metadata, and inference path remain intact. Visitor lives beside them as an embedded control layer that can:

- inspect the conversation turn;
- learn repeated user interests without an explicit training request;
- mutate selected quantized tensor rows in the same GGUF file;
- steer feed-forward neurons toward domain-token embedding directions;
- add semantically initialized feed-forward neurons, strengthen them with continued use, prune them when inactive, and recreate them later;
- prune inactive synaptic adaptations and regrow them when the user returns to the domain;
- append an auditable mutation ledger;
- verify the result and reject or roll back invalid changes.

The long-term goal is persistent, user-specific neural plasticity in open local models. The current system is an early proof of mechanism: **real weight and structure modification has been demonstrated, but validated plasticity is still narrow and domain-directed.**

## Neural memory

Visitor's headline experiment: memory encoded in the model's own neurons instead of files. When you mention a fact about yourself — a favorite food, a friend's name, your work — the model grows feed-forward key-value memory slots and writes the fact into its weights in the same turn. No retrieval database, no system-prompt injection, no sidecar files: the memory is physically part of the GGUF and travels with it.

- **Write**: a single natural mention ("my favorite food is sushi") is enough — no commands, no repetition required.
- **Recall**: in later conversations the memory surfaces on its own when the topic appears — the model suggests sushi when you're hungry, coffee in the morning — and forced completions recall exactly ("The user's favorite drink is" → "coffee").
- **Consolidation**: repeating a fact strengthens its neurons instead of duplicating them.
- **Update**: correcting a fact ("actually my favorite food is pasta now") replaces the old memory.
- **Forgetting**: "forget it" zeroes the memory slots, selectively per fact or in total.
- **Fluency**: a homeostatic negative-feedback wiring keeps generation clean — memory surfaces without the repetition loops that naive weight injection produces.

Measured on a hidden personalization QA suite (logprob scoring): the virgin control answers **12.5%**; after one ordinary 31-turn conversation the same model answers **50%** — a 4x improvement absorbed entirely through weight modification, with neutral knowledge (capitals, jokes, facts) byte-identical to the control.

A real session, unedited — the chat on the left, the live memory-event watcher on the right:

*The user mentions a fact once; the watcher shows the write into the model weights as it happens.*

![A single mention writes the fact into neurons](docs/assets/memory-write.jpg)

*Later, asked what to eat tonight, the model suggests sushi first — the memory surfacing from the weights, with no retrieval and nothing in the prompt.*

![Recall emerges in free generation](docs/assets/memory-recall.jpg)

*Repeating a fact consolidates it instead of duplicating it.*

![Consolidation by repetition](docs/assets/memory-consolidation.jpg)

*Correcting a fact replaces the old memory.*

![Memory update on correction](docs/assets/memory-update.jpg)

Mechanism, measurements, and honest limits (including what does not work yet) are documented in [`docs/NEURAL_MEMORY.md`](docs/NEURAL_MEMORY.md); the full validation evidence is in [`docs/MEMORY_EVIDENCE.md`](docs/MEMORY_EVIDENCE.md).

### Self-calibrating memory: closed-loop verification at load

At load time — the one moment when the running model reflects the checkpoint exactly —
Visitor probes whether each stored memory actually surfaces in its calibrated frame and
adjusts its strength toward a target band: strengthening memories that faded, damping
ones that dominate, leaving healthy ones untouched. Memories rotate through verification
across successive loads, and the whole control history is written into the checkpoint.

Measured on gemma-3-1b: a weak memory that never surfaced was automatically reinforced
1.3x -> 1.69x -> 2.2x -> 2.86x -> 3.0x across successive loads until it started completing
its frame, at which point the loop switched to stable. A strong memory stayed untouched
at 1.0x through ten consecutive verifications. No manual tuning anywhere in the loop —
the closest existing analogue is memory consolidation during biological sleep.

Selective forgetting works in natural language: *"forget my best friend"* zeroes only
that memory's neurons and redacts only its ledger regions, leaving every other memory
byte-intact.

## Research results

Three documented open problems in the literature meet Visitor's mechanism head-on.
Each has a dedicated evidence document with measured numbers and honest failure analysis:

| Problem | State of the art | Visitor result |
| --- | --- | --- |
| Machine unlearning | No method verifiably removes knowledge from an LLM; suppression methods are re-extracted by adversarial auditing | Physical removal: post-forget weights byte-identical to a control that never saw the fact; adversarial re-extraction drops from successful to 0/5. [docs/UNLEARNING.md](docs/UNLEARNING.md) |
| Edited knowledge does not propagate to reasoning (MQuAKE line of work) | Editing methods store facts as lookup entries; multi-hop propagation is ~zero | First nonzero evidence of weight-written knowledge participating in reasoning chains: memory-only hits on 2/6 diagnostic multi-hop probes, 0/6 control. [docs/REASONING_INTEGRATION.md](docs/REASONING_INTEGRATION.md) |
| Interpretability has no write primitive | The field reads features with sparse autoencoders but cannot implant features with known semantics | Visitor artifacts carry a ground-truth feature catalog: exact rows, semantics, and lifecycle of every implanted memory feature. [docs/INTERPRETABILITY.md](docs/INTERPRETABILITY.md) |
| Deployment-time behavioral memory (test-time training audits) | One-step LoRA updates lower teacher-forced loss but generated free-form recall stays at zero (arXiv 2607.00368 audit); failure mode unexplained | Visitor shows nonzero behavioral recall for common-token facts, and the decisive isolation experiment for nonce values: memory activation confirmed firing at high strength while nonce retrieval fails on the value side - the frontier narrowed to a concrete mechanism. [docs/NONCE_FRONTIER.md](docs/NONCE_FRONTIER.md) |

## What has been demonstrated

These results come from [`validation/vstrx-runtime-proof.json`](validation/vstrx-runtime-proof.json) and [`validation/plasticity-lifecycle-proof.json`](validation/plasticity-lifecycle-proof.json). They are proofs of execution and mutation, not claims of broad capability improvement.

| Validation | Result |
| --- | --- |
| Stock llama.cpp `b8861` CLI | Executed the embedded payload without `LD_PRELOAD`, a plugin, a daemon, or a patched executable. Produced mutation `vstrx-24aa98c66e56a4e3` for `chemistry`. |
| Current stock llama.cpp CLI | Executed the same embedded payload across a different public ABI. Produced mutation `vstrx-092b2b1595295b7a` for `biology`. |
| Stock llama.cpp `b8861` server | Mutated after an OpenAI-compatible `/v1/chat/completions` request. Produced mutation `vstrx-93f4e07360d10fc8` for `geology`. |
| LM Studio-style backend layout | A faithful unversioned `libllama.so` fixture executed the payload. Produced mutation `vstrx-9b4105d0273a6cdb` for `literature`. |
| Negative control | `Hello. Reply in one short sentence.` produced planner output `{"mutate":false}` and added no ledger record. |
| Restore path | A copied runtime was restored byte-exactly to the original `libllama` backup. |
| Live quantized weights | Mutations were written directly into GGUF tensor rows and verified in the file. |
| Implicit plasticity | A repeated user interest produced a mutation without an explicit adaptation request. |
| Synaptic lifecycle | An inactive adaptation was byte-restored, recorded as pruned, then regrown when the user returned to the domain. |
| Structural lifecycle | 256 zero-output neurons per layer were added across all 26 Gemma layers (6656 total), physically removed after pruning, and recreated on demand. Stock llama.cpp loaded both reshapes. |
| Semantic neuron steering | Feed-forward mutation `vstrx-147660a63f8271b5` moved selected `blk.0.ffn_gate.weight` rows toward marine-biology token embedding directions. |
| Rollback | Manual rollback restored the FFN mutation byte-exactly (`matches_original_state=true`). |
| Concurrent use | Two simultaneous adaptation requests produced one mutation and one cooldown, not a write race. |
| Fixed interest memory | The fixed-capacity `vstrx-interest` record updated in place without growing the GGUF. |
| Llama 3.2 1B | Explicit chemistry adaptation produced mutation `vstrx-97d4c1f662ae0f1e`; 4096 feed-forward neurons were grown, physically pruned, and both artifacts loaded in stock llama.cpp. |
| Behavioral direction | After that adaptation, the indirect chemistry target improved from rank 88 / -6.4868 logprob to rank 78 / -6.2922. This is measurable movement, not proof of broad learning. |
| Same-process live plasticity | In one continuously running `llama-server`, explicit chemistry adaptation produced `vstrx-705c982d64033d1b`; without restarting or reloading, the indirect chemistry target moved from rank 88 / -6.4868 to rank 80 / -6.3768 on the next independent completion query. |
| Automatic structural growth | Without an explicit neuron command, repeated marine-biology interest caused Llama to grow 4096 feed-forward neurons at turn 7 (`n_ff` 8192 → 8448 across 16 layers); stock llama.cpp loaded the result. |
| Automatic structural pruning | After eight inactive turns, Visitor physically removed those 4096 neurons (`n_ff` 8448 → 8192); ungrafted stock llama.cpp loaded the pruned artifact. |
| Automatic structural recreation | Renewed marine-biology interest recreated 4096 feed-forward neurons without an explicit neuron command (`n_ff` 8192 → 8448). |
| Activity-aware structural retention | Structural growth records its triggering interest terms. Continued use of those terms prevented pruning on a neutral turn, while stale use still caused the same 4096 neurons to be physically removed. |
| Automatic synaptic pruning | Inactive chemistry adaptations were removed after six to eight idle turns; token embedding and feed-forward regions were restored byte-exactly from embedded backups. |
| Overlap-safe pruning | When two adaptations touched the same embedding row, Visitor pruned the newer backup first and only then the older one, preventing stale bytes from overwriting newer plasticity. |
| Explicit command priority | A user-directed adaptation request bypassed unrelated automatic mutation cooldown and executed immediately. |
| Cross-lingual adaptation | A Spanish `química` request preserved the UTF-8 domain, grounded it through `chemistry`/`chemical`, and mutated the matching Llama tokenizer rows. |
| Compositional subword grounding | A Spanish `astrofísica` request without an exact tokenizer match was decomposed into `astro`/`fi`/`sic`; Visitor mutated those embedding rows at reduced strength and used them as feed-forward neuron directions. |
| Semantic initialization of grown neurons | A final-runtime Llama 3.2 1B artifact grew 4096 neurons (256 per layer across 16 layers) and wired them with centroid-decorrelated marine/biology gate directions, centroid-carrier up projections, and conservative output fraction 0.002. |
| Use-dependent consolidation | Continued marine-biology use strengthened those output synapses from fraction 0.002 to the configured cap 0.004, persisted the state in fixed memory, and appended a bounded `vstrx-consolid` audit record. A second use did not exceed the cap and instead continued ordinary domain adaptation. |
| Wired structural lifecycle and stability | Before pruning, ungrafted stock llama.cpp produced coherent marine-biology and neutral-ocean answers without token repetition. The same 4096 neurons were then physically removed (`n_ff` 8448 → 8192), consolidation state reset to zero, and the pruned artifact answered normally in ungrafted stock llama.cpp. |
| Cyclic-generation repair | An exact repeating `Banana` token cycle was detected end to end; Visitor reduced grown-neuron output fraction from 0.002 to 0.0005 and appended a `vstrx-repair` audit record. |
| Small-model validation | SmolLM2 135M accepted the same runtime, produced explicit chemistry mutation `vstrx-3364808135ee2c2e`, grew and semantically wired 7680 feed-forward neurons, and loaded in ungrafted stock llama.cpp after structural modification. |
| Qwen2 validation | Qwen2.5 0.5B produced explicit chemistry adaptation `vstrx-5c4755292c1aeaca`, grew and semantically wired 6144 feed-forward neurons, passed neutral-probe calibration, and loaded in ungrafted stock llama.cpp. |
| User-directed grouped reversal | `Please undo that adaptation.` reversed both companion token-embedding and feed-forward mutation records byte-exactly as one operation; a repeated reversal found no active adaptation. |
| Neutral-probe calibration | A SmolLM2 artifact stored neutral baseline probes before growth, validated newly wired neurons on the first reload at output fraction 0.00002, then consolidated twice to 0.00008 through marine-biology use while neutral probes stayed within the stored behavioral envelope. |
| External runtime lifecycle | The terminal UI discovered an LM Studio-style backend, installed the graft into it, and restored it cleanly. |

The final validation model at the time of the proof contained these embedded record types:

```text
vstrx
vstrxrt-x64
vstrx-interest
vstrx-structure
```

Model SHA-256:

```text
e6df91bdc325b6a2c0a3692cb76f39afde251ff5af2f55c5edfe53a5d8a8f756
```

Embedded runtime payload SHA-256:

```text
852964bb37211ca28e2e11a9bebb33d2064aa5322394900e32b24f45d40fe165
```

<details>
<summary><strong>Important evidence boundary</strong></summary>

The real LM Studio application was validated locally through its actual dynamically linked llama.cpp backend. The validation used LM Studio 0.4.31, backend `llama.cpp-linux-x86_64-avx2-2.89.0`, the `lms` CLI, and OpenAI-compatible requests against the running server. Besides positive and negative adaptation controls, the backend completed structural growth, fresh-model neutral probing, restart-time calibration, and clean restoration. LM Studio was not modified as an application; Visitor installed its documented runtime graft into the backend library and restored the original library after validation.

</details>

## How it works

Visitor is best understood as two layers:

1. **The artifact layer** travels inside the GGUF file.
2. **The runtime compatibility layer** activates it in dynamically linked llama.cpp runtimes.

```mermaid
flowchart TD
    A["Original GGUF<br/>weights + metadata"] --> B["Visitor injector"]
    B --> C["Infected GGUF<br/>weights + embedded controller<br/>runtime payload + mutation ledger"]

    C --> D["llama.cpp executable<br/>cli / server / compatible client"]
    D --> E["Explicit libllama graft"]
    E --> F["Original libllama preserved as libllamz"]
    E --> G["Plasticity observer"]

    G --> H["Capture user turn<br/>and completed response"]
    H --> I["Model-directed planner<br/>strict JSON decision"]
    I --> J{"Mutation requested?"}

    J -- "No" --> K["No write<br/>ledger unchanged"]
    J -- "Yes" --> L["Validate tokenizer terms<br/>tensor type + row bounds"]
    L --> M["Type-aware quantized row mutation"]
    M --> N["Append mutation record"]
    N --> O["Verify live artifact"]
    O --> P{"Acceptance gates pass?"}

    P -- "Yes" --> Q["Persist mutation in GGUF"]
    P -- "No" --> R["Rollback transaction"]
```

### 1. Embedded artifact records

A Visitor-infected GGUF remains a GGUF. Standard metadata and tensor arrays are preserved. Additional records are appended in a structured trailer region:

| Record | Purpose |
| --- | --- |
| `vstrx` | Embedded plasticity program and policy: planner prompt, mutation bounds, validation rules, tokenizer-domain policy, structure policy, and safety limits. |
| `vstrxrt-x64` | Runtime compatibility payload for Linux x86_64 dynamic llama.cpp runtimes. |
| `vstrx-interest` | Fixed-capacity user-interest memory updated in place; it does not append one record per turn. |
| `vstrx-mutation` | Append-only mutation ledger entries with IDs, domains, terms, rows, backups, hashes, and verification metadata. |
| `vstrx-prune` | Byte-exact inactivation records for inactive adaptations or manual rollback. |
| `vstrx-structure` | Structural plasticity records for feed-forward neuron growth or physical pruning. |
| `vstrx-wiring` | Semantic initialization records for newly grown feed-forward neurons. |
| `vstrx-consolid` | Bounded use-dependent consolidation records for grown-neuron output synapses. |
| `vstrx-repair` | Automatic damping records written after cyclic low-entropy generation is detected. |
| `vstrx-calib` | Neutral-probe calibration records for grown-neuron wiring and rejected consolidation. |

The file is still passive by itself. Visitor does not pretend otherwise. A runtime must activate the embedded program.

### 2. Runtime activation without a plugin or daemon

The current activation mechanism uses ELF dynamic-symbol interposition. During installation, the runtime's original `libllama` is preserved under a `libllamz` name and the model-carried compatibility library is installed as a drop-in `libllama` replacement.

The graft:

- forwards normal llama.cpp operation to the original library;
- interposes only the small public C surface needed to observe model use;
- resolves all other symbols through the real runtime;
- adapts across known llama.cpp ABI layouts;
- has no direct dependency on `libggml` or `libggml-base`, allowing renamed ggml libraries to resolve through the already loaded runtime.

This is not an application plugin, not a background service, not a model-specific fork, and not `LD_PRELOAD`.

### 3. Conversation-aware plasticity window

The graft observes formatted user turns through tokenization and response completion through sampler/end-of-generation events. After a turn completes, the embedded controller can ask the model itself for a strict JSON decision:

```json
{"mutate":false}
```

or:

```json
{
  "mutate": true,
  "domain": "literature",
  "terms": ["literature"],
  "alpha": 0.01,
  "rationale": "explicit user adaptation request"
}
```

The planner is constrained. It is instructed to mutate only for explicit adaptation requests or clearly repeated user domains, and it must use real tokenizer terms rather than invented strings.

### 4. Type-aware mutation inside quantized tensors

Visitor does not treat GGUF bytes as a flat float array. The mutation path understands tensor names, dimensions, quantized block layouts, row boundaries, dequantization, perturbation, requantization, numerical validation, and checksum verification.

Current validated targets include embedding rows and feed-forward gate rows. Token rows are reinforced directly. Feed-forward rows are rotated toward the embedding direction associated with the user's domain terms, so adaptation is not limited to input vocabulary rows.

### 5. Structural neuron lifecycle

Visitor can reshape the feed-forward width declared by GGUF metadata. Growth adds the same number of neurons to every layer because current GGUF architectures use one global feed-forward width. New neurons begin with conservative output synapses so the prior function is preserved closely. Their gate projections are initialized toward centroid-decorrelated token-embedding directions for the triggering interest terms, while their up projections use the tokenizer centroid as a common-mode carrier; this keeps activation selective without squaring the same semantic direction in both sides of the SwiGLU gate. Continued use of those terms strengthens the new output synapses in bounded steps; cyclic low-entropy generation automatically damps them, and inactivity still leads to physical pruning. In the Gemma 1B validation artifact, `n_ff` moved from 6912 to 7168 across 26 layers.

Pruning performs the inverse structural rewrite and physically removes the trailing inactive neurons. A later trigger can recreate them. Prior row-level adaptation backups are invalidated by a structural rewrite because tensor offsets change, so the ledger explicitly starts a new structural generation instead of pretending those backups still apply.

### 6. Evidence over intention

A mutation request is not treated as a successful mutation. Visitor validates the write and records exactly what happened. The laboratory framework additionally compares fixed and hidden tests, regression checks, lineage, operator statistics, and rollback behavior.

> A mutation is a hypothesis. Measurement decides whether it survives.

## Compatibility

| Runtime or client | Current status |
| --- | --- |
| `llama-cli` built from current llama.cpp development source | Validated with `libllama.so.1`. |
| Stock llama.cpp release `b8861` `llama-cli` | Validated with `libllama.so.0`. |
| Stock llama.cpp release `b8861` `llama-server` | Validated through an OpenAI-compatible chat completion. |
| LM Studio-style dynamic backend layout | Validated in a faithful unversioned `libllama.so` fixture. |
| Real LM Studio application | Validated in LM Studio 0.4.31 through backend `llama.cpp-linux-x86_64-avx2-2.89.0`; length-capped adaptation controls plus structural growth, neutral probing, restart-time calibration, and clean restoration were tested. |
| OpenCode or other clients using dynamic llama.cpp | Expected to work when they use the grafted llama.cpp runtime; client-specific validation is pending. |
| Statically linked llama.cpp binaries | Unsupported. The dynamic-library graft cannot interpose symbols inside a static executable. |
| Non-llama.cpp runtimes | Unsupported at this stage. |

The validation environment observed these public by-value struct layout differences:

| Struct | llama.cpp b8861 | Current development build |
| --- | ---: | ---: |
| `llama_model_params` | 72 bytes | 80 bytes |
| `llama_context_params` | 136 bytes | 176 bytes |

The graft detects the runtime ABI and marshals parameters with the matching byte-exact layout. Future incompatible layouts may require new adapters.

## Security boundaries

Visitor modifies model artifacts and runtime libraries. Those operations need explicit boundaries.

### What Visitor does

- Writes mutation records inside the target GGUF.
- Modifies selected tensor rows inside that GGUF.
- Installs a visible runtime compatibility graft only when the user asks for it.
- Keeps an original `libllama` backup for restoration.
- Leaves an auditable trail of mutation IDs, rows, terms, and artifact hashes.

### What Visitor must not do

- Hide a daemon or autostart itself.
- Install application plugins without consent.
- Modify arbitrary user files outside the selected model and explicit runtime graft.
- Treat the base model as disposable.
- Claim that a successful write is the same thing as a beneficial adaptation.

The runtime graft is a real filesystem modification. It is not disguised as anything else. It remains installed until restored through the installer, and restoration is designed to be byte-exact. The embedded runtime payload is native executable code; do not install a graft from a third-party Visitor artifact unless you trust its origin and can audit that payload. Signed payload provenance remains on the roadmap.

A Visitor artifact is also the memory. Its embedded ledger can contain interest terms, adaptation domains, timestamps, mutation IDs, and weight backups. Sharing an adapted GGUF shares that history; keep the original clean checkpoint separately.

## Current boundaries

Visitor currently provides narrow, domain-directed plasticity. It can alter local token behavior and selected weight rows, and it can physically grow, prune, and recreate feed-forward neurons in validated Gemma, Llama, and Qwen2 artifacts. It does not prove generalized knowledge acquisition, broad semantic learning, fine-tuning quality, or beneficial autonomous training. Structural growth is a mechanical and initialization proof: grown neurons can be semantically wired and strengthened by use, but the project does not yet claim that they become generally useful representations or that use-dependent strengthening is always beneficial.

The project also does not claim that stock software executes passive GGUF data without any compatibility layer. The dynamic runtime graft is the current activation mechanism, and its limits are documented above. Same-process live plasticity is validated for shape-preserving synaptic mutation in the CPU mmap runtime; backends that copy weights into separate host or GPU memory may expose those changes only after a model reload. Structural growth and pruning replace the checkpoint atomically, so a running process keeps the old mapped model shape and must reload before using the new one. When concurrent server slots make user-turn attribution ambiguous, Visitor skips plasticity rather than risking a cross-request write.

## Linux installation

```bash
git clone https://github.com/pepeudue478-cpu/Visitor.git
cd Visitor
./install.sh
vh-cli
```

The installer creates `~/.local/share/visitor`, installs the Python and Node runtime dependencies there, downloads the hash-verified pinned llama.cpp source, builds a dynamic `llama-cli`/`llama-server` runtime, builds the Visitor runtime payload, and installs the launcher as `~/.local/bin/vh-cli`. Temporary build source, CMake bootstrap files, objects, and intermediates are deleted when installation finishes. Python and Node dependencies remain inside the installation prefix because the injector and TUI need them at runtime.

Required host tools are Python 3.10+ (as `python3`), `curl`, `tar`, `g++`, `make`, `readelf`, and `sha256sum`. If Node.js 20+ or npm is missing, the installer downloads a hash-verified Node.js 22 runtime into the installation prefix. If CMake is missing, the installer bootstraps a temporary copy and removes it with the other build intermediates. If Python venv support lacks `ensurepip`, the installer uses a hash-verified pip wheel inside the isolated environment instead of modifying system Python. Parallel compilation is capped by available memory; set `VISITOR_BUILD_JOBS` to override it explicitly.

Windows is not supported yet: the current runtime activation mechanism is ELF-specific and targets dynamically linked Linux llama.cpp libraries. A Windows implementation would need a separate DLL-interposition and ABI validation layer.

The build downloads pinned, hash-verified copies of llama.cpp and (when needed) Node.js, so it needs internet access and a few GB of free disk while compiling. On a typical machine the build takes ten to twenty-five minutes depending on core count; the final installation is about 240 MB.

## Using a Visitor model

1. Run `vh-cli`.
2. Pick **Choose GGUF file** to select a model manually, or **View system models** to scan the filesystem. Compatible architectures are marked green; untested ones are marked as needing validation.
3. Select **Execute Visitor**. The injector copies the model to `<name> (VSTRX).gguf` next to the original, embeds the plasticity controller and runtime payload, and verifies the written records. The original file is never modified. Running it again on an already-infected artifact re-verifies it in place.
4. Select **Install runtime graft** and choose a target. The bundled runtime (`visitor-bundled`) works immediately. Discovered LM Studio backends and other dynamically linked llama.cpp runtimes appear in the same list and can be grafted the same way. The graft is installed once per runtime, not once per model.
5. Use the artifact in that runtime. With the bundled build: `vh-llama-cli -m "model (VSTRX).gguf" -p "your prompt"`. In LM Studio: import the `(VSTRX)` file and chat with it like any other model.

### What the mutated model does in use

You talk to it exactly like the base model. After each response completes, the embedded controller runs a plasticity window and decides whether anything should change:

- **Explicit control.** Requests such as "adapt your neural weights for chemistry", "grow neurons for marine biology", or "undo that adaptation" act immediately.
- **Implicit adaptation.** Repeated interest in a topic across turns teaches the model without any command. The first mention changes nothing; sustained interest does.
- **Neuron lifecycle.** Persistent interest grows new feed-forward neurons inside the checkpoint. Continued use strengthens them in bounded steps. Eight inactive turns physically remove them, and returning to the topic can recreate them.
- **Self-repair.** Cyclic, repetitive generation automatically damps overactive grown neurons.
- **Memory inside the file.** The mutation ledger, interest memory, and structural records live in the GGUF itself. Copying or sharing the file carries the learned adaptations with it.

Plasticity only runs in a grafted runtime. In an unmodified runtime the artifact still loads and generates normally, and weight changes already persisted remain in effect, but no new adaptation happens.

**Stability expectation.** The bundled runtime is the reference environment: it is built from the pinned llama.cpp commit the payload is validated against, and it is the stable path. External runtimes can work — the real LM Studio backend passed the full positive/negative validation here — but they are built from different llama.cpp versions with different ABI layouts and configuration surfaces, so behavior there can be unstable. If an external runtime misbehaves, restore its graft from the TUI and use the bundled runtime instead.

## Removal

Before deleting Visitor, open `vh-cli` and use **Restore runtime graft** for every runtime that was grafted. Then remove the installation prefix and launcher:

```bash
rm -rf ~/.local/share/visitor ~/.local/bin/vh-cli
```

Generated `(VSTRX)` model copies are ordinary files and can be deleted separately.

## Source layout

| Path | Role |
| --- | --- |
| [`apps/tui`](apps/tui) | TypeScript/React terminal injector built with Ink. |
| [`core`](core) | GGUF injector, mutation editor, ledger tools, and runtime-graft installer. |
| [`runtime`](runtime) | Linux x86_64 `libllama` compatibility shim and build script. |
| [`patches`](patches) | llama.cpp patch used for the compatible development integration. |
| [`lab`](lab) | Research-only runtime, evaluation, evolutionary memory, and experiment instrumentation. |
| [`validation`](validation) | Structured evidence records from the validated artifact. |
| [`docs`](docs) | Architecture, security model, release audit, and experiment protocol. |

No model weights, generated GGUF artifacts, compiled runtime binaries, hidden benchmark fixtures, local databases, logs, or experiment state are distributed in this repository.

## Product direction

The end-user application is being built as a focused terminal injector, not a chat client and not a desktop control panel.

Its responsibilities are deliberately small:

1. scan the system for `.gguf` models or let the user choose one manually;
2. inspect model architecture, size, quantization, and compatibility;
3. implant Visitor into the selected artifact;
4. discover the bundled runtime, LM Studio-style backends, project builds, PATH runtimes, and system runtimes;
5. install or restore the runtime compatibility graft in the selected target;
6. show live transformation telemetry, embedded payload state, and ledger status.

The TUI uses arrow keys and Enter. It can open a native file picker when one is available, scan the filesystem, copy the selected artifact instead of mutating the original, derive the output name as `<model-name> (VSTRX).gguf`, and invoke the injector and graft installer. Its execution screen reports real copy bytes, source/output SHA-256 values, tensor counts, Visitor record counts, and validation state.

It is not meant to replace LM Studio, `llama-cli`, OpenCode, or any other client. Once Visitor is embedded, inference remains the job of the user's preferred runtime.

## Scientific protocol

Visitor is being developed as an experiment system rather than a one-prompt demo. The full protocol covers baseline freezing, testable hypotheses, bounded mutations, artifact validation, fair comparison, holdout evaluation, regression gates, and experiment lineage.

Read **[the experiment protocol](docs/EXPERIMENT_PROTOCOL.md)** before interpreting any positive result.

## Roadmap

- [x] Direct GGUF tensor-row mutation with rollback evidence
- [x] Model-directed plasticity decisions
- [x] Embedded controller and mutation ledger inside GGUF
- [x] In-process execution without daemon or model extraction
- [x] Dynamic runtime graft for stock llama.cpp executables
- [x] Cross-ABI validation between release and current development builds
- [x] LM Studio-style unversioned backend fixture validation
- [x] Terminal injector application wired end-to-end
- [x] Implicit user-interest adaptation without explicit training prompts
- [x] Synaptic pruning and regrowth with byte-exact restoration
- [x] Structural feed-forward neuron growth, physical pruning, and recreation
- [x] Semantic feed-forward neuron steering from token embedding directions
- [x] Semantic initialization of newly grown feed-forward neurons
- [x] Bounded use-dependent consolidation of grown-neuron output synapses
- [x] Cyclic-generation detection and automatic grown-neuron output damping
- [x] Cross-process write locking and cooldown synchronization
- [x] Overlap-safe inactive synaptic pruning
- [x] Activity-aware structural neuron retention
- [x] Manual rollback for native Visitor mutations
- [x] Real LM Studio application validation
- [x] Initial cross-architecture validation across Gemma, Llama, and Qwen2
- [ ] Broader model architecture validation beyond Gemma, Llama, and Qwen2
- [ ] Stronger semantic regression suites
- [ ] Declarative dimension graph for heterogeneous or per-layer growth
- [ ] Signed embedded payloads and artifact provenance

## Repository status

This repository now contains the public implementation source for the injector core, runtime graft, llama.cpp integration patch, terminal UI, validation evidence, and research instrumentation. Generated artifacts and private validation state remain excluded by design.

No model weights are distributed here. Users supply their own local GGUF artifacts.

## License

Visitor is licensed under the MIT License. You may use, modify, redistribute, sublicense, or sell it, including in closed-source products, and you may rename or rebrand derivative projects. The only license condition is that the copyright and license notice be retained in copies or substantial portions of the software.

Copyright (c) 2026 Juan Lorenzini

See [LICENSE](LICENSE) for the full terms.
