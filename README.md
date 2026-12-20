# Visitor

<p align="center">
  <strong>An experimental system for evolving language models through controlled weight mutations.</strong>
</p>

<p align="center">
  <em>Inspect. Mutate. Evaluate. Keep what earns its place.</em>
</p>

---

Visitor explores a simple, ambitious question:

**Can a language model help discover changes to its own weights—and can those changes survive objective evaluation?**

Visitor works with local model artifacts (including GGUF), applies targeted mutations, and compares the resulting model against its baseline. The goal isn't to blindly rewrite weights or celebrate a single lucky output: it's to run reproducible experiments, measure what changed, and retain improvements only when evidence supports them.

## The loop

```text
Baseline model
     │
     ▼
Diagnose a weakness ──► Propose a targeted mutation
                              │
                              ▼
                       Apply to a copy
                              │
                              ▼
                    Run targeted + general tests
                              │
                              ▼
                 Compare with baseline / regressions
                         │             │
                      improved      regressed
                         │             │
                    keep change    reject / restore
                         │
                         ▼
                 Next experiment
```

## Design principles

- **Measured progress** — evaluate changes with explicit tests and metrics, not vibes.
- **Reversibility** — preserve the baseline and make every mutation auditable.
- **Targeted experiments** — connect a proposed change to a diagnosed weakness and a testable hypothesis.
- **Regression checks** — improvements on one prompt must not quietly wreck unrelated behavior.
- **Reproducibility** — track hashes, mutation details, and evaluation results so experiments can be repeated.
- **Model-assisted, externally checked** — a model may suggest or help apply a change; evaluation decides whether it stays.

## Current direction

Visitor is an evolving research and engineering project. The initial experiments focus on GGUF model-weight mutation, controlled A/B comparisons, and validating that a mutation can be applied and exactly restored. The broader goal is an iterative improvement pipeline that accumulates only verified gains.

## Roadmap

- [ ] Model and tensor inspection utilities
- [ ] Mutation proposals tied to concrete behavioral hypotheses
- [ ] Reproducible mutation logs and artifact hashes
- [ ] Targeted evaluation suites and baseline comparisons
- [ ] Generalization tests and regression gates
- [ ] Automatic accept / reject / rollback cycle
- [ ] Experiment history and cumulative improvement tracking

## Safety rails

Visitor is experimental. Mutating model weights can degrade quality, destabilize outputs, or produce misleading gains on narrow tests. Keep untouched backups, evaluate on held-out prompts, and never treat a single metric as proof of general intelligence or broad capability improvement.

## Philosophy

> Evolution without evaluation is just damage with a dramatic name.

Visitor aims to make model self-improvement less mystical and more scientific: a loop of hypotheses, controlled changes, evidence, and rollback when the evidence says no.

---

<p align="center">
  <sub>Experimental tooling for model evolution. Keep the baseline. Trust the tests.</sub>
</p>
