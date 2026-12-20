# The missing write-half of interpretability

## The asymmetric state of the field

Mechanistic interpretability - the program Anthropic and others pursue - is
entirely a **read** science. Sparse autoencoders decompose activations into
features; researchers then study what those features mean. Anthropic's own
writeups document the remaining hard problems: superposition, missing features
("dark matter"), cross-layer superposition, and scalability. All of these are
problems of *reading* a network you cannot control.

What the field does not have is a **write** primitive. Nobody can implant a
feature with exact known semantics into a real model and then observe how the
network integrates it. Interpretability without a write primitive is astronomy
without telescopes you can aim: you can catalog, but you cannot experiment.

## Visitor is a write primitive

Every memory write in Visitor implants neurons whose function is known exactly,
because it was chosen at write time:

- the **key direction** is known (what input pattern activates the neuron),
- the **value direction** is known (what the neuron injects into the residual
  stream when active),
- the **homeostatic wiring** is known (feedback suppression once the content
  has been generated).

This produces something that has never existed in interpretability research:
**ground-truth features inside a running model**. You do not have to guess what
feature 4821 in layer 9 encodes - you put it there, and its label is exact.

## What this enables

1. **Controlled circuit experiments.** Implant a feature, then use standard
   interpretability tooling to observe how attention and downstream MLPs route
   around it, amplify it, or ignore it. The difference between the implant and
   the network's response to it *is* the science.
2. **Validation ground truth for SAEs.** Run a sparse autoencoder over a model
   with implanted features: does the SAE recover them? Implanted features are
   the first objective test of whether SAEs find real structure or hallucinate
   it. This directly attacks the "missing features / dark matter" problem -
   for the first time there is a way to know what fraction of true features an
   SAE recovers, because the true set is known by construction.
3. **Feature lifecycle studies.** Visitor memories consolidate, update, and are
   forgotten - physical weight events with known timestamps. Interpretability
   researchers can watch a feature being born, strengthened, and deleted, and
   measure what the rest of the network does at each step.

## Honest scope

Visitor implants a specific class of feature (key-value memory in FFN
slots). It does not write arbitrary directions into arbitrary components, and
the base model's pretrained features remain as opaque to write-access as
everyone else's. The claim is narrow and real: this is the first system where
any ground-truth features exist inside a production-scale model at all.
