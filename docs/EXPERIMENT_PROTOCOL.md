# Experiment protocol

> This document describes the intended protocol for Visitor. It is a research specification, not a claim that every stage is automated in the current repository.

## Why this exists

A weight mutation is a hypothesis about model behavior. The experiment must make that hypothesis falsifiable and keep the original artifact recoverable.

The unit of progress is not "the model answered one prompt better". It is a recorded change that improves a predeclared target, survives independent checks, and does not violate regression limits.

## 1. Freeze the baseline

Before mutation, record:

- Original model SHA-256 and file size.
- GGUF version, architecture metadata, quantization version, alignment, and tensor inventory.
- Inference runtime and exact version/commit.
- Tokenizer, chat template, system prompt, context length, and generation configuration.
- Evaluation-suite identifier and content hash.

The baseline must be immutable. Work on a separate candidate copy. A failed candidate must never overwrite the source model.

## 2. State a testable hypothesis

Every mutation proposal should identify:

1. The observed weakness.
2. The evidence used to identify it.
3. The target tensor(s) and region, if known.
4. The intended behavioral effect.
5. The metric expected to change.
6. The guardrail metrics that must not regress.

"Make the model smarter" is not a testable hypothesis.

## 3. Apply a bounded mutation

A mutation record should include:

- Mutation ID and parent experiment ID.
- Tensor names, types, dimensions, and selected indices/ranges.
- Transformation and parameters.
- Before/after tensor checksums where practical.
- Candidate artifact SHA-256.
- Tool version and execution log.

Never treat arbitrary GGUF bytes as ordinary floating-point arrays. GGUF tensor entries carry a type, shape, and offset; the data region follows the format's alignment rules. Quantized tensors require type-aware decoding and encoding or a compatible writer.

## 4. Validate the artifact before inference

Reject a candidate immediately when any of these checks fail:

- The file cannot be parsed.
- Tensor names, types, dimensions, or offsets are inconsistent.
- Required metadata is missing or changed unexpectedly.
- The inference runtime cannot load the candidate.
- The source baseline hash changed.

A model that no longer loads is not an improvement.

## 5. Compare baseline and candidate fairly

Use the exact same inference environment for both models:

- Same runtime and hardware path where possible.
- Same tokenizer and chat template.
- Same system prompt and conversation formatting.
- Same context and output limits.
- Same sampling parameters and seeds for stochastic runs.

Separate evaluation data into distinct roles:

| Split | Purpose |
| --- | --- |
| Target | Measures the weakness the mutation intends to address. |
| Validation | Helps choose among mutation candidates. |
| Holdout | Tests whether the effect generalizes beyond the prompts used to design the mutation. |

Keep holdout prompts out of mutation proposal and tuning. Public benchmarks can be contaminated; private or freshly authored test cases help, but no single mitigation guarantees uncontaminated evaluation.

## 6. Measure more than one thing

Use a metric set appropriate to the hypothesis:

- **Target signal:** token rank, token log-probability, task accuracy, or another predeclared measure.
- **Behavioral quality:** rubric-scored outputs or task-specific correctness.
- **Generalization:** held-out prompts and variations of the original test.
- **Regression:** unrelated capabilities, formatting, instruction following, refusal behavior, and stability.
- **Integrity:** load success, structural checks, artifact hashes, and rollback verification.

Do not combine incomparable metrics into one number without a documented weighting scheme.

## 7. Decide before looking at the result

Define acceptance thresholds before running the experiment.

A candidate should only be accepted when:

- The target improvement is larger than the declared noise/tolerance.
- Holdout results support the same direction of change.
- No protected regression metric crosses its limit.
- The artifact passes structural and inference validation.
- The experiment can be reproduced from its recorded inputs.

Otherwise reject it and preserve the baseline. A result that is ambiguous should remain ambiguous—not be promoted as a win.

## 8. Preserve the complete experiment record

Suggested record:

```yaml
experiment_id: exp-0001
parent_experiment: null
baseline:
  sha256: "<baseline-hash>"
  architecture: "<architecture>"
  quantization: "<quantization>"
runtime:
  name: "<runtime>"
  version: "<version-or-commit>"
hypothesis: "<falsifiable statement>"
mutation:
  method: "<method>"
  tensors: []
evaluation:
  target_suite: "<suite-id>"
  holdout_suite: "<suite-id>"
  config_hash: "<config-hash>"
results:
  target_delta: null
  holdout_delta: null
  regression_summary: null
decision: pending
candidate_sha256: "<candidate-hash>"
```

Do not commit model weights, private prompts, or licensed datasets to the repository unless their redistribution terms permit it.

## Research references

- [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize)
- [Hugging Face Evaluate: evaluation considerations](https://huggingface.co/docs/evaluate/considerations)
- [Hugging Face evaluation guidebook: benchmark contamination](https://github.com/huggingface/evaluation-guidebook/blob/main/contents/automated-benchmarks/tips-and-tricks.md)
