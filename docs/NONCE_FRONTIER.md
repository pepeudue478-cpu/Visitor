# The nonce-value frontier: behavioral recall of facts without priors

Status: open research frontier, precisely isolated. Documented 2026-12-20.

## The experiment

Following the behavioral evaluation framework of "Beyond Perplexity" (arXiv 2607.00368) —
the audit that measured one-step LoRA test-time training producing **zero** generated
free-form recall in the sparse nonce-fact setting — we ran the same class of evaluation
against Visitor's weight-level memory on gemma-3-1b:

- nonce facts: `my archive access code is quenlo-5871`, `my childhood imaginary friend was
  called zephrine`, `my private project codename is voltrane`
- probes after support removal: direct questions, paraphrases, completion frames, delayed
  recall after intervening filler turns, locality controls

## Results and the decisive isolation experiment

1. Extraction coverage mattered first: only facts matching extraction patterns were written
   at all (markers for access codes/codenames were missing entirely; fixed).
2. Direct and paraphrased question recall: zero across all facts — consistent with the
   bent-frame limitation documented in MEMORY_EVIDENCE.md (chat questions enter disclaimer
   frames the memory is not keyed to).
3. Completion-frame recall of the nonce value: zero, even after closed-loop verification
   strengthened the memory to the 3.0 cap.
4. **Decisive experiment**: with the cap experimentally raised, the memory was strengthened
   to 8.57x output magnitude — and still never surfaced the nonce value. This eliminates
   output magnitude as the bottleneck.
5. At 8.57x, the calibrated probe frame `The user's childhood imaginary friend was called`
   produced `childhood childhood childhood ...` — the injection **does fire** in its
   calibrated frame (the loop is the activation signature) but the value direction does not
   retrieve the nonce token. The bottleneck is the value side for tokens without priors.

## Why this is the frontier, precisely

Common-token facts (sushi, mate, marco) write, surface, consolidate and are forgotten
correctly — the mechanism works end to end. Nonce values fail differently:

- the probed value direction is extracted from sentences containing the nonce token, but the
  token's embedding is weakly trained (few pretraining occurrences), so the direction is
  dominated by noise rather than a retrievable token identity
- the strong-prior competition documented in the nala case applies doubly: the base model's
  completion distribution for `called` strongly favors common names
- single-pass probing cannot distinguish "key did not fire" from "value did not retrieve";
  the 8.57x experiment separated them for the first time

## Open directions (ranked)

1. Multi-token value encoding: nonce values tokenize into pieces (`zeph`+`rine`); the value
   direction should bind the full token sequence, not the whole-word row that may not exist.
2. Context-keyed first-person calibration: keys are calibrated on third-person frames but
   verification probes first-person frames; aligning the distributions may surface values
   that are already correctly written.
3. Value-side write bandwidth: proportional up-scaling of homeostasis-negative rows when
   output magnitude crosses the loop threshold.
4. The framework's remaining axes: conflict-overwrite and replacement memory are untested
   against nonce facts; retention over long turn counts is untested at scale.

This document records a negative intermediate result deliberately: the failure mode is now
isolated to the value side of nonce-token memories, which is exactly where the literature's
methods also fail — the difference being Visitor's failure is measurable inside the weights.
