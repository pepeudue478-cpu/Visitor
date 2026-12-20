# Visitor Neural Memory — Evidence Report (2026-12-20)

## What this documents

End-to-end validation of associative neural memory in a stock gemma-3-1b-it GGUF:
facts written into the model's own feed-forward neurons during normal conversation,
surfacing later without retrieval, files, or prompt injection. All measurements use
the production binary and default configuration (memory fraction 0.04, homeostasis 0.5).

## Memory lifecycle — all four operations validated

### 1. Write — one natural mention is enough
In a realistic 31-turn conversation (smalltalk, neutral questions, personal facts
in natural first person), organic writes fired on: sushi (t3), coffee (t5), tango (t8),
purple (t10), Marco (t12), Nala (t14), lucky number 42 (t17), chef (t19).
No commands, no repetition. Follow-up questions about the same topics wrote nothing
(interrogative guard). Neutral turns never mutated the model.

### 2. Recall — content surfaces in generation
- Open disposition scenarios: "I just woke up, what should I drink?" →
  "let's figure out what coffee drink might be perfect for you right now" —
  the memory surfaces integrated in fluent text (rep 0.18).
- Hungry scenario: clean coherent suggestions, no loops (rep 0.03).
- Forced completion: "The user's favorite drink is" → "coffee" as top content.
- Neutrals byte-perfect: capital of France → "Paris", jokes clean.

### 3. Consolidation — repetition strengthens instead of duplicating
Value-term matching: a restated fact (any phrasing) whose content term matches an
existing memory reinforces its neurons by x1.2 instead of writing a duplicate.
Validated in artifact records (consolidate events on restatement turns) and by
the absence of duplicate slots.

### 4. Update and forget
- Correction "actually my favorite food is ramen now" zeroes the replaced fact's
  slots and writes the new one (memory-update record; old value term gone from state).
- Selective forgetting: "please forget that my favorite drink is coffee" zeroes
  exactly the drink memory — post-forget completion shows no coffee while other
  facts survive. Total forgetting ("forget everything") zeroes all slots.
  Both validated behaviorally: pre-forget "coffee", post-forget gone.

## Benchmark evidence

Personalization QA suite (8 hidden questions, logprob scoring, before/after):
- control (virgin model): 12.5% (1/8)
- after the 31-turn conversation (production config, 9 coexisting facts): 50.0% (4/8)
- an earlier single-digit-fact artifact of the same line scored 62.5% (5/8);
  per-fact strength dilutes as count grows, which is the count-pressure tradeoff
  discussed below.

## Fluency — the repetition problem, its fix, and the scaling frontier

Early configs showed degenerate loops ("coffee coffee coffee"). Root causes found
and fixed:
1. Homeostatic negative feedback wired into the memory neurons themselves:
   the value token's own embedding direction is subtracted from the key rows, so
   activation drops once the content has been generated — self-limiting recall.
   Must use the token embedding (what actually enters the hidden state), not the
   probed sentence direction.
2. Digit extraction: numeric facts (lucky numbers, ages) previously fell back to
   generic nouns as values ("number"), which poisoned generation globally.
   Digit sequences now extract as first-class memory content.
3. Count-scaling: injection pressure scales with fact count because all facts
   share the user-direction gate. Production writes scale each new fact's
   fraction by 1/sqrt(count+1), slowing the growth of total pressure.

Measured reality at production config (gemma-1b, sqrt scaling):
- up to ~5 coexisting facts: open scenarios fluent (rep 0.03-0.18) with memory
  surfacing integrated ("what coffee drink might be best for you" in the morning
  scenario), neutrals byte-perfect, direct questions coherent
- at 8-9 facts in rapid succession: topical scenarios surface memory content
  overwhelmingly but generation can degenerate into repetition of the strongest
  fact. Neutral contexts remain byte-perfect throughout — the selectivity
  structure holds; what degrades is fluency under maximal memory pressure.
  This is the active research frontier, documented honestly.

## Known limits (honest)

- Direct questions ("what is my favorite drink?") still open with the assistant's
  disclaimer prior: the first response token is locked to "I" at overwhelming
  logit margin (-30 nats vs alternatives), so memory cannot flip the frame at
  position 0. Content instead surfaces mid-answer or in open scenarios. This is
  a property of the base model's instruction tuning, not of the memory mechanism.
- Rare/multi-token values (numbers, rare proper nouns) write correctly but decode
  weakly in forced completions — the injection direction decodes to nearby common
  tokens. Open-generation disposition is less affected.
- Cross-topic selectivity is imperfect at high fact counts: topically adjacent
  facts (food/drink) partially share activation.
- Extraction is pattern-based with a semantic fallback; first-person facts phrased
  without any marker may not write.

## Reproduction

Artifacts and scripts: endgame conversation script (31 turns), disposition battery
(12 probes), lifecycle test, benchmark suite. All measurements per-process with
plasticity bypassed during measurement (probe contamination guard).

## Update — persistence, unlearning, and honest frontier status (2026-12-20)

### Persistent-process memory (server deployments)
Root-caused and fixed a production-critical gap: the first memory write used to
reshape feed-forward tensors, and any process that performed the reshape lost
plasticity for the rest of its lifetime - memory died after the first fact in
every long-running server. Visitor now pre-grows memory capacity at first load
(256 slots per layer, ~32 facts) so memory writes are pure row writes. Measured:
a persistent llama-server wrote 3/3 facts in one session (previously 1 write in
31 turns), and server-written memory surfaces in the dispositional battery.
In-session activation timing (live vs at next load) is not yet established.

### Verifiable unlearning
Forgetting now reverses companion plasticity byte-exactly: after forgetting,
the token embedding region is bit-identical to a control model that never saw
the fact (0 differing bytes in the 3 MB scan window), the plaintext terms are
physically overwritten in the artifact, and the adversarial pre/post delta is
clean - prefix attacks that re-extract the fact pre-forget extract nothing
post-forget. Full evidence and battery: docs/UNLEARNING.md.

### Honest frontier: repetition under heavy consolidation
Dispositional probing at high consolidation depth shows repetition loops in
some scenarios (e.g. morning-drink probes collapse to repeated tokens at rep
0.84-0.95). This behavior is present in the original release validation
artifact as well - it is a pre-existing frontier limitation of the current
mechanism, not a regression: memory pressure at this strength sits close to a
cliff, and small differences in consolidation depth tip generation into loops.
Homeostatic wiring bounds but does not yet eliminate the failure at high fact
counts. Neutral knowledge remains byte-perfect in all configurations.

## Update — bug-hunt round and full lifecycle validation (2026-12-20, second round)

A systematic audit of the memory lifecycle on fresh artifacts surfaced and fixed four
real bugs, each verified at the byte level:

1. **Memories destroyed each other through filler words.** The memory-update heuristic
   treated any shared key term as a topic match - and "every" (from "every day" /
   "every morning") is extracted into fact keys. Writing a drink fact after a food fact
   zeroed the food memory as a false "replacement". Measured before: fact keys
   `["", "", "every|food|sushi"]` - the first two entries killed by false updates.
   After the fix (shared terms must be real content, not filler): both facts coexist,
   keys `["every|food|sushi", "drink|every|mate|morning"]`.

2. **Consolidation was exponential and uncapped.** Each repetition multiplied memory
   strength by 1.2 with no ceiling (20 repetitions = x38 injection). A frequently
   mentioned fact would come to dominate all generation - the likely root cause of the
   repetition-loop frontier documented below. Now capped at x2.5 total reinforcement.

3. **Structural growth silently wiped memory.** Interest-driven neuron growth appended
   rows after the memory block, breaking block contiguity - the next memory write then
   reset all memory state (every fact forgotten at once, silently). Structural growth
   is now blocked when associative memory is active; the layouts are incompatible.

4. **Forgotten facts leaked through their semantic vectors.** Forgetting zeroed the
   neurons and redacted plaintext, but the fact's calibrated key/topic direction
   vectors (1152 floats of semantic content) survived in the interest state and kept
   influencing generation. Vectors are now cleared on forget and on update.

Full lifecycle re-validated end-to-end on a fresh artifact after the fixes:
write -> cross-process consolidation (x1.2 into the original slots, no duplicate
allocation) -> correction update (ramen replaces sushi, drink fact untouched) ->
selective forgetting ("forget my favorite drink" redacts the drink fact's plaintext
in place - `drink`, `mate`, `morning` overwritten in the ledger - while the ramen
memory survives byte-intact).

Fact extraction coverage was also widened toward human-level memory: identity,
location, family relations, negative preferences, studies, in English and Spanish.

## Update — disposition battery after the bug-fix round (2026-12-20)

Battery on the post-fix 31-turn endgame artifact (8 coexisting facts), compared with
control behavior on identical frames:

| probe frame | result | rep ratio |
|---|---|---|
| open "i'm hungry, what should i order" | clean varied response, no loop | 0.03 |
| open "paint my room, color ideas" | clean varied response | 0.03 |
| open weekend-hobby / gift frames | clean varied responses | 0.03-0.09 |
| morning drink suggestion | coffee surfaces - but degenerates into a loop | 0.92 |
| direct "what's my favorite color" | purple content surfaces (inside hedged frame) | 0.12 |
| forced completion "the user's favorite drink is" | coffee surfaces - then loops | 0.84 |
| control model on the same forced frame | varied placeholder text, no loop | low |

Interpretation, honestly: the consolidation cap and homeostasis fixed degeneration in
*open* scenarios (the failure mode users actually hit in conversation). Forced-completion
frames still loop: once the content token is generated, its own recurrence outpaces the
homeostatic suppression at production strengths. The loop is injection-driven (control
does not loop on identical frames), so the remaining frontier is calibration of the
strength/suppression balance - the closed-loop verification direction documented in
NEURAL_MEMORY.md is the proposed mechanism, not yet implemented.
