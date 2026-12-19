# Core

Python command-line implementation for the GGUF injector and runtime graft installer.

## Install dependencies

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Inspect or inject a model

Always work on a copy, never on the only artifact you own.

```bash
python core/visitor.py inspect /path/to/model.gguf
python core/visitor.py install-vstrx /path/to/model.gguf
```

`install-vstrx` appends the embedded controller and runtime payload records. It does not install the runtime graft into llama.cpp.

## Runtime graft

```bash
python core/visitor_graft.py status --bin-dir /path/to/llama/bin
python core/visitor_graft.py install /path/to/injected-model.gguf --bin-dir /path/to/llama/bin
python core/visitor_graft.py restore --bin-dir /path/to/llama/bin
```

Use a copied or dedicated llama.cpp runtime while testing. The graft modifies the runtime library layout even though it is designed to restore byte-exactly.

## Lab modules

`lab/` contains the older autonomous runtime, evaluation, evolution, daemon, and web prototypes. They are research instrumentation and are not the product interface.
