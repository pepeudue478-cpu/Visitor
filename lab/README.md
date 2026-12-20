# Lab instrumentation

This directory contains research-only validation code used to measure Visitor's plasticity loop.

- `visitor_runtime.py`: local llama-server harness and mutation orchestration.
- `visitor_eval.py`: benchmark evaluation helpers.
- `visitor_evolution.py`: persistent evolutionary memory and operator statistics.
- `visitor_lab.py`: experiment runner, ablations, population validation, and self-evolution controls.

These files are instrumentation, not the product interface and not a hidden runtime. Hidden benchmark fixtures, generated experiment state, model artifacts, local logs, and database files are deliberately excluded from the repository.

The product installer does not install lab-only web dependencies. To run the optional local experiment interface, install Flask explicitly in a research environment:

```bash
pip install 'Flask==3.1.3'
```
