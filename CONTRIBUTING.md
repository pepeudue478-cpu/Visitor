# Contributing to Visitor

Visitor is open to contributions: experiments, measurements, runtime work, documentation, and validation on new models.

## Before writing code

- Open an issue first for anything beyond a small fix. Neural plasticity is an experimental research area — a design conversation before a large change saves everyone time.
- Negative results are welcome contributions. A measured experiment that does not work, documented honestly, is as valuable as one that does.
- Keep claims precise. Visitor's credibility comes from documenting exactly what was measured, on which model, with which controls.

## Ground rules

- Never commit API keys, credentials, or personal data.
- Test mutations on copies of models, never on the only copy of an artifact.
- Validation claims need a control comparison (virgin model or neutral context) to be merged.
- Follow the existing style: concise C++, plain Python, comments only where the code is not self-explanatory.

## Areas that need help

- Validation on more architectures (Mistral, Phi, larger Qwen/Gemma sizes).
- The scaling frontier: memory pressure beyond ~8 coexisting facts.
- Windows runtime support.
- Recall quality: direct-question framing versus dispositional surfacing.
