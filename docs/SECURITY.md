# Security model

Visitor modifies files. Treat it like a weight editor and runtime installer, not like a normal model viewer.

## Bounded writes

The intended write set is:

- the selected `.gguf` artifact;
- mutation, pruning, interest, and structural records in that artifact;
- a temporary sibling file during structural rewrite, replaced atomically and removed after commit;
- the explicitly selected llama.cpp runtime directory when installing the compatibility graft;
- the original `libllama` backup used for restoration.

Visitor must not scan for secrets, modify arbitrary user files, install autostart entries, or keep a hidden daemon running.

## Runtime graft disclosure

Installing the graft changes the runtime library search result. The original library is copied and preserved under a `libllamz` name. Restore copies that backup back byte-exactly and removes the graft artifacts.

This design is visible and reversible, but it is still a runtime modification. Install it only into a runtime you control, and prefer a copied or dedicated llama.cpp backend while testing.

The embedded runtime payload is native executable code. Never install a graft from a third-party Visitor artifact unless you trust its origin and can audit the embedded payload. Create artifacts locally with the injector whenever possible. Signed payload provenance is still a roadmap item, so artifact trust is currently a user decision rather than a cryptographic guarantee.

## Network behavior

The product injector does not require a remote model API or telemetry endpoint. Research/lab code can start local loopback services for evaluation. Those services are for local testing only and should not be exposed to a network interface.

## Privacy

A Visitor artifact is the memory. Its embedded ledger can contain interest terms, adaptation domains, mutation IDs, timestamps, and weight backups. Sharing an infected GGUF shares that history with the model. Keep the original clean checkpoint separately and do not distribute an adapted artifact unless its embedded history is acceptable to share.

## Model safety

- Keep the original model outside the mutation path.
- Never mutate the only copy of an artifact.
- Treat a successful write as a mutation, not as proof of a beneficial adaptation.
- Run target, holdout, and regression checks before keeping a candidate.
- Do not run the graft in a production inference service until concurrency, rollback, and ABI behavior have been validated for that runtime.

## Publication boundary

Do not commit model weights, hidden benchmark content, local lab state, generated runtime binaries, machine-specific absolute paths, credentials, or user prompts containing private data.
