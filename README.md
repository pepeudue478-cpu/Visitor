<p align="center">
  <img src="assets/visitor-hero.svg" alt="Visitor — model evolution lab" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-early%20research-D97736?style=flat-square" alt="Early research" />
  <img src="https://img.shields.io/badge/model%20format-GGUF-39352F?style=flat-square" alt="GGUF" />
  <img src="https://img.shields.io/badge/license-MIT-6B806C?style=flat-square" alt="MIT License" />
</p>

<h1 align="center">Visitor</h1>

<p align="center">
  <strong>A controlled experimentation loop for model-weight evolution.</strong><br />
  <em>The model proposes. The evidence decides.</em>
</p>

<p align="center">
  <a href="#the-idea">The idea</a> ·
  <a href="#how-the-loop-works">How it works</a> ·
  <a href="#early-experimental-signal">Early results</a> ·
  <a href="docs/EXPERIMENT_PROTOCOL.md">Experiment protocol</a>
</p>

---

## The idea

What happens when a language model is allowed to help investigate and modify its own weights?

**Visitor is an experimental framework for exploring that question with local models, GGUF artifacts, bounded mutations, and external evaluation.**

The ambition is not to let a model rewrite itself and declare victory. Visitor is designed around a stricter loop:

- diagnose a measurable weakness;
- propose a mutation that could address it;
- apply the change to a separate candidate artifact;
- compare the candidate against an untouched baseline;
- keep the change only when the evidence supports it.

The model can help form the hypothesis. **It does not get to grade its own homework.**

## How the loop works

```mermaid
flowchart TD
    A["Baseline model<br/>hash + metadata"] --> B["Diagnose a measurable weakness"]
    B --> C["Propose a bounded mutation"]
    C --> D["Create an isolated candidate"]
    D --> E["Validate GGUF structure and loadability"]
    E --> F["Run target evaluation"]
    F --> G["Run holdout and regression checks"]
    G --> H{"Predefined acceptance gates pass?"}
    H -- "Yes" --> I["Keep candidate + record experiment"]
    H -- "No" --> J["Reject candidate + preserve baseline"]
    I --> K["Next hypothesis"]
    J --> K
    K --> B
```

Every iteration should leave an audit trail: what changed, why it changed, which model was tested, how it was tested, and why the candidate was accepted or rejected.

## Early experimental signal

A local proof-of-concept run explored whether a narrowly targeted weight mutation could measurably change a model's token preference.

| Observation | Before | After |
| --- | ---: | ---: |
| Target token rank | 890 | **464** |
| Target token log-probability | -9.417 | **-8.458** |
| Tensor rows modified | — | 13 |

The target token moved up in rank and its log-probability became less negative in that specific test.

**Important:** this is one exploratory, prompt-level observation—not a benchmark, not a general capability score, and not proof that the model became broadly more capable. Reproducible experiment logs and the complete test harness still need to be published in this repository.

## The non-negotiables

| Principle | What it means in practice |
| --- | --- |
| **Baseline first** | Never mutate the only copy of a model. |
| **Type-aware editing** | Respect tensor names, dimensions, data types, offsets, and GGUF alignment. |
| **Hypothesis-driven** | Every mutation must predict a measurable effect. |
| **Independent evaluation** | The evaluator—not the proposing model—decides whether a change survives. |
| **Regression gates** | A local win is rejected when protected behavior degrades beyond its limit. |
| **Reproducibility** | Record hashes, runtime settings, mutation parameters, and test-suite versions. |
| **Rollback by design** | A candidate that fails validation is discarded without touching the baseline. |

## Why GGUF needs special care

GGUF is a structured binary format, not a flat array of interchangeable floats. A file contains metadata and tensor descriptors; each tensor descriptor identifies its name, dimensions, type, and data offset. Tensor data is aligned according to the format rules. Quantized tensors also use type-specific representations, so a raw byte edit can corrupt the artifact or produce meaningless values.

Visitor's intended handling model is therefore:

1. inspect and validate the container;
2. identify the selected tensor and its exact representation;
3. decode or edit through a type-aware path;
4. write a new candidate while preserving required metadata and layout;
5. reopen it with the intended inference runtime before evaluating behavior.

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and the [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize).

## Evaluation: no victory laps on one prompt

A meaningful mutation must survive more than the prompt that inspired it.

Visitor is being designed around three distinct evaluation layers:

- **Target tests** — does the proposed change affect the diagnosed weakness?
- **Holdout tests** — does the effect carry over to prompts not used to design or tune the mutation?
- **Regression tests** — did unrelated behavior, formatting, instruction following, or stability get worse?

Baseline and candidate runs must use matching inference conditions: runtime, tokenizer, chat template, system prompt, context length, sampling parameters, and seeds where applicable.

Public benchmarks can be contaminated, and different chat templates or tokenization choices can distort comparisons. Evaluation design must record those details instead of treating every output as directly comparable.

For the proposed procedure, see **[the experiment protocol](docs/EXPERIMENT_PROTOCOL.md)**.

## What Visitor is — and is not

**Visitor is:**
- a research project exploring controlled model-weight mutations;
- focused initially on local models and GGUF artifacts;
- interested in model-assisted hypotheses plus external validation;
- built around reproducibility, regression checks, and rollback.

**Visitor is not:**
- a claim of autonomous or general intelligence;
- a one-click model enhancer;
- a replacement for fine-tuning, training, or careful evaluation;
- evidence that any arbitrary mutation will improve a model.

## Project status

This repository is at an early research stage. The README, visual identity, and experiment protocol are in place; the reusable implementation and automated pipeline are not yet published here. There is intentionally no install command or usage example until those interfaces exist.

### Roadmap

- [x] Initial local proof of concept for a targeted mutation and A/B signal
- [x] Define a baseline-first, reversible experimentation philosophy
- [x] Document a reproducible experiment protocol
- [ ] Publish GGUF inspection and tensor-inventory tooling
- [ ] Implement type-aware, bounded mutation operators
- [ ] Add artifact integrity and inference-load validation
- [ ] Build target, holdout, and regression evaluation suites
- [ ] Add automatic accept / reject / rollback gates
- [ ] Track experiment lineage and cumulative verified changes

## Research foundations

These are the primary references informing the project:

- [GGUF specification — ggml-org](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize)
- [Hugging Face Evaluate — evaluation considerations](https://huggingface.co/docs/evaluate/considerations)
- [Hugging Face Evaluation Guidebook — benchmark contamination](https://github.com/huggingface/evaluation-guidebook/blob/main/contents/automated-benchmarks/tips-and-tricks.md)
- [GitHub README documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)

## Philosophy

> A mutation is a hypothesis. A benchmark is the interrogation.

Visitor is an attempt to make model evolution less mystical and more scientific: controlled changes, measurable outcomes, honest failures, and only the improvements that survive scrutiny.

---

<p align="center">
  <sub>Keep the baseline. Trust the tests. Let evidence do the talking.</sub>
</p>
