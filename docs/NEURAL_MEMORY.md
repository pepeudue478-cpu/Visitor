# Neural memory design

Status: design + v1 implementation notes. This document describes how Visitor replaces file-based assistant memory (the industry standard of writing facts about the user into markdown or database files outside the model) with memory encoded directly in the model's weights.

## Goal

When a user states a fact about themselves — a preference, a name, a project, a constraint — the model should come to *know* it the way a brain knows things: as a physical change in its own circuitry. Retrieval should not be a lookup step. When the trigger context appears in a later conversation, the forward pass itself should pull the fact into the residual stream. No retrieval augmented generation, no sidecar files, no system-prompt injection. The memory travels inside the GGUF artifact because it is literally made of the artifact's own neurons.

## Why feed-forward neurons

Transformer feed-forward networks are key-value memories (Geva et al., 2021). Each FFN neuron acts as a matcher: its gate/up rows form a *key* that decides which input contexts activate it, and its column in the down projection is the *value* it writes into the residual stream when active. Pretrained models already store factual knowledge this way. Visitor's structural growth machinery already knows how to append new neurons to every FFN layer, grow them, strengthen them with use, and prune them after inactivity. Memory therefore becomes a special case of machinery that already exists: grown neurons are addressable memory slots.

## Encoding a fact

A user fact decomposes into a trigger and a content. Example: "me gusta el mate" has trigger tokens around *mate* and content direction pointing at the user's positive preference.

Encoding proceeds in four steps inside the plasticity window:

1. **Fact extraction.** The shim scans the user turn for first-person fact patterns in English and Spanish (`i like`, `i prefer`, `my <x> is`, `remember that`, `me gusta`, `prefiero`, `mi <x> es`, `recordá`). Explicit invocations (`remember`/`recordá`) encode immediately. Casual statements encode on first sighting too but with lower write strength, and reinforce on repetition. Extraction is heuristic and runs in microseconds — no extra inference pass.

2. **Slot allocation.** If the fact reinforces an existing memory, its neurons are reused. Otherwise 32 new neurons are grown (the minimum aligned growth unit) in the final FFN layer. The slot indices are recorded in the ledger so the memory is individually addressable for reinforcement and forgetting.

3. **Key-value write.** For each memory slot in the target layer: the gate and up rows are written so the neuron activates when the trigger context is present, using the trigger tokens' embedding directions as the key pattern; the down-projection column is written to inject the content direction, extracted from the model's own final hidden state when completing the fact. The write uses the same quantization-preserving row machinery as domain mutation, so non-target rows remain byte-identical.

4. **Verification and rollback.** A probe measures whether the fact shifted the model's behavior: given a neutral trigger context, fact-consistent tokens must rise in the output distribution while canary tokens must not collapse. If the probe fails, the exact bytes are rolled back and the failure is journaled.

## Forgetting

Memory slots inherit the standard lifecycle: use reinforces them, and eight inactive turns prune them. Because each memory is a recorded set of slot indices, forgetting is per-fact rather than global. Re-mentioning a forgotten fact regrows fresh slots — the same recreation cycle interests already use. The user can also say `forget that` / `olvidate de eso`, which triggers immediate pruning of the most recent memory write.

## What this is not (yet)

Honest limits of v1:

- The key pattern is built from token embedding directions, not from full contextual hidden states, so activation is topic-triggered rather than exact-phrase-triggered. This matches how aggressive the write strength should be: weak enough to bias, not override.
- Content directions are single hidden-state vectors. Complex multi-part facts are stored as several independent memories, not as structured relational knowledge.
- There is no cross-model transfer. A memory lives in the artifact it was written into.
- Verification measures distribution shift, not semantic correctness. A memory can be measurably present and still be expressed clumsily by a small model.

## Speed prerequisite

Memory writes must be invisible, which means the plasticity window cannot cost minutes per turn. The dominant cost in the original design is process spawning: planner, probes and direction extraction each reload the model. The runtime therefore keeps a session-scoped probe server (spawned when a Visitor model loads in a grafted runtime, killed when the process exits), reducing each probe to an HTTP round trip. Nothing persists beyond the runtime process lifetime.

## Empirical findings (2026-12-19, v2 key-value slots)

The key-value slot implementation writes correctly end-to-end: extraction, lazy
block growth (256 slots per block, aligned to the Q4_K quantization block),
zero-initialized inert slots, key wiring (content + user-reference directions,
bidirectional polarity), value wiring (content directions into down-projection
columns), ledger records, in-GGUF state persistence, and forgetting by zeroing.

Measured retrieval behavior on SmolLM2-135M and gemma-3-1B:

- output fraction 0.005-0.04: no measurable effect in generation.
- output fraction 0.1: memory content demonstrably surfaces — content tokens in
  the input strongly echo into the output ("What does the user collect?" ->
  degenerate collect-repeat, impossible in the control), and memory content
  ("love") emerged once in a fresh generation without being present in context.
- True associative recall (content emerging from user-reference context alone,
  with no content token present) is not yet demonstrated.

Open problems, in order of importance:

1. Calibration: the window between "no effect" and "echo corruption" is narrow
   in small models. The default is conservative (0.02); tune per model.
2. Measurement: behavioral probes are noisy. A logprob-based harness comparing
   content-token probability in mutated vs control artifacts is needed.
3. Key quality: static embedding directions approximate hidden states poorly in
   deeper layers. Runtime hidden-state capture would enable calibrated keys.
4. Attention transport: injection happens at key-token positions; reaching the
   generation position depends on attention, which is weak in small models.

Additional decisive measurement (same evening, gemma-3-1B, montevideo memory):

- fraction 0.5: the output distribution in user-context completion probes
  collapses completely (top token becomes whitespace at ~94% vs city names in
  the control). This proves the memory neurons DO fire in user-reference
  contexts — but the injected magnitude destroys structure instead of
  surfacing content, and the content token still does not win.
- Identical-to-16-decimals outputs at low fractions confirm slots contribute
  nothing measurable when weakly fired; the firing threshold is sharp.
- Conclusion: keys fire and values propagate, but the value direction
  (input-embedding direction of the content token) does not reliably decode
  back into the content token after traversing the remaining layers. The
  residual stream in mid/late layers is not in embedding space. Next
  experiments: wire values only in the last layers (near the output head,
  where the logit lens shows embedding-space alignment), keys only in early
  layers (near embedding space), and hidden-state calibrated key directions.


## Research log 2026-12-19 (afternoon, local-only, not yet released)

Experiments on gemma-3-1b with logprob-delta measurement (n_probs=1500, mutated vs control):

1. Calibrated hidden-state keys (v3): implemented via in-process embeddings extraction. Keys are selective (user vs neutral context) but produce no measurable content boost when wired in late layers at any fraction 0.1-0.5. Direction measured at the final post-norm output does not match the pre-norm FFN input space. Negative result.
2. Early-layer static keys (layers 0-4, exact embedding match) with `up=gate` fix: keys fire measurably in user contexts (city-answer distribution shifts).
3. "montevideo" is a bad test target: absent even from control top-1500 logprobs. Rare multi-part tokens need unrealistic boost. Switched validation to common-token facts ("pizza").
4. First associative recall evidence: fact "my favorite food is pizza" at fraction 2.0 -> probe "The person talking to you prefers eating" surfaces ` pizza` as TOP-1 token (-0.99) vs control -5.30. Content emerges from user context alone.
5. Selectivity defect: keys mixing content terms (food/pizza) fire in neutral food contexts ("breakfast" embeddings correlate). Fix: user-reference-only keys (user/you/your/preference); content keys behind VSTRX_MEMORY_CONTENT_KEYS opt-in.
6. Open: suppression anomaly (some user probes show pizza lower than control), neutral leakage at high fractions, consistency across phrasings. Values are now written in all layers while keys wire only in the early range (VSTRX_MEMORY_LAYERS env).

## Milestone validated 2026-12-19 evening (local research build)

Geometry that works: gamma-corrected calibrated hidden-state keys wired in the LAST layers (22-27 of 26-layer gemma), values written in all layers, static user-reference keys removed from late wiring, fraction sweet spot 0.02-0.05.

Evidence (forced-choice logprob deltas, mutated vs control, n_probs=1500):
- pizza fact @0.05: fc2 pizza -0.32 vs -3.54 (x25 boost, top-1), fc3 -0.15 vs -1.37 (top-1); userctx generation coherently discusses pizza; neutral generation fully intact.
- sushi fact @0.03 (stereotype-free validation): sushi boost x7-15 across all probes while control keeps pizza/spicy; neutral intact; sushi surfaces in open generation about user tastes.
- fraction 0.1: generation collapses into repetition; 0.02-0.05 is the viable band on gemma-3-1b.

Mechanism summary: keys fire at generation positions when context is about the user (calibrated against answer-position contexts), values decode directly because injection is near the output head. No positional attention transport required - this was the decisive geometry change.

Open problems: fluency degradation in user contexts at higher fractions, topic-selectivity across multiple facts (all facts currently share user-context keys), auto-calibration of fraction per model, validation at 3B+ scale.

## Validated memory lifecycle (2026-12-19, local research build)

The full memory loop is validated end-to-end on gemma-3-1b and qwen2.5-3b:

1. **Write**: a single mention ("Remember that my favorite food is sushi") writes
   the fact into grown FFN key-value slots with calibrated hidden-state keys
   (contrastive user-context vs neutral directions, gamma-corrected for output
   norm scaling) wired in the last 5 layers; values write in all layers.
2. **Recall**: in fresh sessions, the written content surfaces as the top-ranked
   completion in user-context probes: sushi logprob 0.00 (maximum) in all three
   forced-choice probes vs -6.86 in control; qwen-3b boost x3800. Stereotype-free
   (sushi is not the culturally stereotyped answer). Neutral contexts remain
   byte-identical to control.
3. **Consolidation**: repeating the same fact reinforces the existing slots
   (x1.4 scaling of down-projection rows) instead of duplicating - memory
   strengthens with use.
4. **Forgetting**: "forget it" zeroes all memory slots; probes return to
   control-identical behavior (sushi -6.83 vs -6.86 control).

Multi-fact: three facts coexist with topic-conjunctive keys; drink and dance
probes perfectly correct. Adjacent-topic separation (food/drink) is the open
refinement; cross-topic contrastive calibration (topic key calibrated against
other favorite-topic prompts) is under test.

Defaults: memory_output_fraction 0.03, 8 slots per fact, keys in last 5 layers.
Env overrides: VSTRX_MEMORY_FRACTION, VSTRX_MEMORY_LAYERS, VSTRX_MEMORY_SLOTS,
VSTRX_MEMORY_VALUE_MODE, VSTRX_MEMORY_NO_CALIB, VSTRX_MEMORY_NO_TOPIC.

## Fraction calibration curve (2026-12-19 night, local)

Measured on gemma-3-1b, single writes per fact, free generation at temp 0:

- 0.03: no visible effect - output matches control template verbatim
- 0.06: clean verbalization - "**coffee**" produced as answer with coherent
  continuation, no repetition (rep=0.00), neutral contexts intact
- 0.10: generation collapse - incoherent acceptance babble, memory floods output

The repetition failure mode ("coffee coffee coffee") is a positive feedback
loop: generated content re-activates the topic-conjunctive keys. The 0.05-0.07
zone appears to be where injection is strong enough to surface once but too
weak to sustain the loop. Production default should move from 0.03 to ~0.06,
pending multi-fact interference validation at that strength.

## Production architecture (2026-12-20, validated)

The shipped memory system after the interference/loop research campaign:

**Keys.** Each fact's slots use a two-factor multiplicative gate, taking advantage of
the SwiGLU structure of the FFN: the topic direction (probed hidden-state direction of
the fact's topic in user contexts, orthogonalized against the user direction and
against every other stored fact) is wired into the gate rows, so the silu nonlinearity
squashes off-topic contexts toward zero activation; the user-reference direction
(calibrated hidden-state direction of user-context vs neutral) is wired into the up
rows, scaling activation with how user-referential the context is. This arrangement —
topic in the nonlinear branch, user in the linear branch — is what makes selectivity
structural rather than magnitude-dependent.

**Values.** Content directions are probed in hidden-state space with contrastive
prompts: first-person recall frames the model can actually enter ("I believe you love
X", "I remember you prefer X") against disclaimer frames ("I don't have access to
personal information"). The injected direction therefore carries both the content and
the verbalization disposition, pushing against the instruction-tuning disclaimer
prior. Probed values replaced raw token-embedding directions, which do not match the
residual-stream geometry of late layers.

**Homeostasis.** A fraction (0.5) of the value token's own embedding direction is
subtracted from the key rows at write time. Once the memory content has been
generated, the hidden state contains the generated token's embedding direction, key
alignment drops, and activation falls — negative feedback that breaks the
self-sustaining repetition loop of constant-pressure injection. The feedback must
use the token embedding, not the probed sentence direction: what enters the hidden
state after generation is the generated token itself. This is what allows fraction
0.04 to surface memory in open generation with low repetition instead of
degenerating (0.81-0.95 without homeostasis).

**Value selection.** The content term of a fact is chosen semantically: numbers,
capitalized names, or the most emphasized non-generic term. Digit sequences are
first-class memory content (lucky numbers, ages, dates); they never reach the
generic-noun fallback. Facts whose extraction yields no durable content term are
rejected rather than written degenerate. This matters: a fact stored with a generic
mass-noun value ("number") injects the bare word into unrelated generation and can
poison fluency globally — one bad write is worse than ten good ones.

**Lifecycle.** Writes fire on first mention (pattern extraction, English/Spanish, no
extra inference) or model-mediated semantic extraction. Repetition consolidates
(x1.2). Correction replaces: a new fact sharing exactly one topic term with an
existing fact but differing in content zeroes the old slots before writing.
"forget it" / "forget everything" zeroes memory independently of the adaptation
system, selectively per fact when the fact is identifiable.

**Validated behavior** (gemma-3-1b, 9 coexisting facts, fraction 0.04):
- open topical scenarios surface memory content integrated in fluent generation
  (sushi in order suggestions when hungry, coffee in morning drinks, purple in
  room color ideas) with no degenerate repetition
- forced completions recall exactly ("The user's favorite drink is" -> "coffee")
- neutral contexts byte-clean (Paris, jokes, facts)
- personalization benchmark: 12.5% control -> 62.5% adapted
- scaling frontier: up to ~5 coexisting facts, generation stays fluent with
  memory surfacing (rep 0.03-0.18 in open scenarios). At 8-9 rapidly accumulated
  facts, topical scenarios can degenerate into repetition of the strongest memory
  under maximal pressure; neutrals remain byte-perfect. Writes scale by
  1/sqrt(count+1) as production default; bounded-pressure scaling is the active
  research frontier.
- direct questions show the bent-frame pattern: the disclaimer frame bends and
  the content surfaces mid-response. The first response token is locked to the
  assistant prior ("I" at logprob ~0 vs alternatives below -30), which is a
  physical limit of instruction tuning, not of the memory: verbalization uses
  the frames the model can enter.

## Persistence in long-running processes

Memory capacity is pre-grown the first time a grafted model loads: the artifact
grows its own memory block (256 slots per layer, about 32 facts) before serving
a single token, and the block starts zeroed - functionally invisible until
written. This matters because memory writes inside an existing block are pure
row writes: they never reshape tensors, so plasticity keeps working for the
lifetime of any process. Without pre-growing, the first memory write reshaped
the feed-forward tensors and every long-running server or UI session needed a
restart before it could write anything again - memory effectively died after
the first fact in exactly the deployments people actually use.

Because llama.cpp maps weights with MAP_SHARED, row writes land in the file
immediately and are durable across restarts; whether they become active inside
the already-running session depends on kernel page-cache coherence for the
mapped pages, which we have not verified either way - treat in-session
activation as unproven and restart activation as guaranteed.

## Configuration

Neural memory is enabled by default. To disable it, set `memory_enabled` to false in the mutation configuration of the graft. Injection intensity is `memory_output_fraction` (default 0.04, count-scaled). Writes only occur when the user volunteers personal facts; casual use triggers nothing.


## In-session activation: measured negative

Tested directly (2026-12-20): a fact written by a persistent llama-server process does
not influence that same process's subsequent generations - neither in topical probes
nor direct recall. Memory activates when the model is loaded fresh (a new process, a
restart), which is why the CLI flow - one process per turn - exhibits recall and the
persistent-server flow does not within the session.

The likely mechanism: ggml repacks quantized tensor data into RAM at load time for
CPU-kernel performance, so the running model no longer reads the mmap'd file bytes that
memory writes update. Even where the mmap is shared, the weights the forward pass
actually uses are the repacked copies, not the file. In-session activation would require
either hooking the repacked buffers or an architecture where memory writes go through
the runtime rather than the file - future work, documented here honestly rather than
claimed.


## Research direction: deferred closed-loop verification

Memory writes are currently open-loop: rows are written from calibration measurements
but the write is never verified to actually surface. A promising architecture is
verification at load time - on model load, probe whether each stored fact surfaces in
its calibrated frames and adjust its strength toward a target band (strengthening weak
memories, damping dominant ones). This mirrors memory consolidation during sleep and
would close the loop that direct-question recall currently lacks, without per-write
inference cost. Not yet implemented.
