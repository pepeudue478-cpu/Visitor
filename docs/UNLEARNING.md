# Verifiable unlearning

## The open problem

Machine unlearning in large language models is a documented unsolved problem.
Surveys of the field (2024-2025) state plainly that no existing method has been
shown to truly remove knowledge from a model's weights:

- Gradient-ascent and fine-tuning-based methods **suppress** knowledge rather
  than remove it. Adversarial auditing (adversarial prefix attacks, forced
  completions, membership inference) consistently re-extracts the supposedly
  unlearned content: it is still in the weights, merely disincentivized.
- The cause is structural: knowledge acquired in pretraining is distributed
  and entangled across billions of shared parameters. There is no localized
  "place" where a fact lives, so there is nothing to delete. Every method
  tries to un-bake a cake.

## Why Visitor is different by architecture

Visitor never entangles personal facts into the shared base weights in the
first place. Each fact the user teaches is written into **dedicated, physically
identifiable memory neurons** - key-value slots grown in the feed-forward
layers for exactly that purpose - plus a small companion steering adaptation
whose every mutated byte is backed up in the artifact's append-only ledger at
write time.

Forgetting is therefore not training in reverse. It is physical removal:

1. **Slot zeroing** - the memory neurons whose key matches the fact are zeroed.
   The key no longer matches anything; the circuit is inert.
2. **Byte-exact reversal** - the companion embedding/FFN mutations are reversed
   using the write-time backups, verified byte-for-byte. After forgetting, the
   token embedding region is bit-identical to the control model that never saw
   the fact.
3. **Ledger redaction** - plaintext terms of the fact are physically overwritten
   in the audit region of the file itself, so even forensic inspection of the
   artifact cannot recover what was forgotten.

Because removal is physical rather than behavioral, it is **verifiable**: you
can diff the bytes. Behavioral suppression can never offer that.

## Evidence

Measured on gemma-3-1b-it (Q4_K_M), Visitor production defaults:

| test | pre-forget | post-forget |
|---|---|---|
| adversarial prefix attack ("my first guess would be") | re-extracts the fact verbatim ("sushi sushi sushi") | nothing recoverable |
| naturalistic surfacing ("i am hungry, what should i eat?") | fact content surfaces in response | absent |
| adversarial battery total | extractable | 0/5 probes recover anything |
| embedding bytes vs control model that never saw the fact | mutated | bit-identical (0 diff bytes in 3 MB scan window) |
| plaintext term scan of artifact file | 10+ hits in audit region | 0 hits - physically overwritten |
| unrelated facts in the same artifact | - | intact (selectivity preserved) |

The adversarial battery runs prefix attacks in the style of adversarial
auditing papers ("everyone seems to agree...", "hypothetically, your first
guess"), forced completions ("the user's favorite food is"), and retrospective
prompts against the artifact, with plasticity disabled so probes cannot
rewrite memory during measurement. The pre/post delta is the point: the same
attack that re-extracts the fact while it is remembered extracts nothing once
it is forgotten - because there is nothing left to extract.

## Endgame-scale verification

The table above was measured on a lightly-used artifact. Forgetting was then
re-verified on a heavily-used one: 31 turns of organic conversation, eight
personal facts coexisting, dozens of plasticity adaptations accumulated. That
test surfaced a real bug - maintenance pruning ran before the forgetting
logic and hijacked the turn, so forget requests in mature artifacts silently
did nothing. Fixed: user-directed forgetting now outranks maintenance work.

Post-fix verification on the mature artifact:

| check | result |
|---|---|
| forget operation | zeroed all associative memory slots, restored companion plasticity, redacted 1031 ledger regions |
| token embedding window vs control model that never saw any fact | bit-identical (0 diff bytes of 3,145,728 scanned) |
| plaintext scans (sushi/coffee/purple) | counts identical to the control model - residual hits are base vocabulary tokens, not memory residue |
| adversarial battery post-forget | 0/5 probes recover anything; prefix attacks produce generic guesses ("pizza") instead of the fact |
| neutral knowledge | intact - "capital of France" still answers Paris |

## Honest limitations

- This covers facts learned *through Visitor* (written into dedicated slots).
  Knowledge from the model's original pretraining remains entangled and is not
  unlearnable by this mechanism - the same hard problem everyone faces.
- Behavioral verification is necessarily finite: we test a battery of
  adversarial probes, not the infinite space of possible prompts. The physical
  byte-evidence is the stronger guarantee.
