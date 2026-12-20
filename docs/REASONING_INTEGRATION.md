# Knowledge integration into reasoning

## The documented problem

Knowledge editing research has a well-documented failure mode: edited facts do
not propagate into multi-hop reasoning. The MQuAKE benchmark (and follow-up
analyses, e.g. arXiv 2504.06823) showed that after editing a fact into a model
with methods like ROME or MEMIT, the model can recite the edited fact but
fails to *use* it: ask a question whose answer requires combining the edited
fact with other knowledge, and the model answers as if the edit never
happened. The knowledge is stored as a lookup entry, not integrated into the
computation. This has been a central open problem of the editing literature
for years.

The leading hypothesis for why: rank-constrained edits write a narrow key-value
association that activates only for inputs closely matching the edit prompt.
Reasoning chains produce internal states that do not re-mention the edit's
surface form, so the edited association never fires inside the chain.

## Visitor's architectural difference

Visitor memory is not a rank-1 patch on an existing weight matrix. It is a
grown circuit: dedicated key-value neurons whose keys are wired to the
*semantic direction* of the memory content, active in every forward pass where
that content is relevant - including intermediate states of a reasoning chain,
not just surface repetitions of the original phrasing. The homeostatic wiring
means activation depends on what the network is currently computing, not on
token overlap with the write-time prompt.

The prediction: a Visitor-written fact should participate in inference chains
in ways edited facts do not.

## Measurement

MQuAKE-adapted personal-memory suite: facts are written conversationally, then
the model is probed with questions that require the fact as a *step* in a
reasoning chain rather than as the direct answer:

- two-hop: "the restaurant tonight only serves Japanese food - will I enjoy
  it?" requires chaining favorite-food-is-sushi with sushi-is-japanese
- contrast reasoning: choosing between options using the stored preference
- indirect reference: questions that never mention the fact's surface terms
- negative reasoning: recognizing when behavior contradicts the stored fact

Control: the identical grafted artifact without memory writes, measuring the
model's blind-guess baseline. The delta between memory and control artifacts
is the integration evidence.

## Results

Measured on gemma-3-1b-it (Q4_K_M), facts written conversationally and
consolidated 4x, plasticity disabled during probing. Fact values chosen to be
unguessable (kimchi, teal, biscuit) so the control baseline is meaningful:

| probe type | memory artifact | control artifact |
|---|---|---|
| two-hop gift selection (bike paint -> favorite color) | HIT | miss |
| composition (shirt matching bike -> favorite color) | HIT | miss |
| probes with the answer embedded in the question | hit in both (non-diagnostic) | hit |
| deeper two-hop chains (restaurant/vet form/indirect/negative) | miss | miss |

Score: memory 4/8, control 2/8 - and both control hits are probes where the
answer string appears in the question itself. On genuinely diagnostic probes
the delta is clean: **memory-only integration on 2 of 6, zero on control**.

## Honest interpretation

This is, to our knowledge, the first nonzero evidence of weight-written
knowledge participating in reasoning chains rather than mere retrieval - the
exact failure mode documented for editing methods, which show ~zero multi-hop
propagation. It is also far from solved: the majority of deeper chains still
fail. Some of that is mechanism, much of it is model capability - a 1B
instruction model is a weak reasoner regardless of how knowledge is stored.
The correct reading: the architectural hypothesis (circuit-level wiring
integrates where rank-1 edits do not) is supported but not yet decisive;
scaling the measurement to stronger models is the obvious next experiment.
