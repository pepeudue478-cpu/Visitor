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
