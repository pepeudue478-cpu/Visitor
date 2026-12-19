# Visitor TUI

TypeScript/React terminal injector prototype built with Ink.

## Run

```bash
cd apps/tui
npm install
npm run dev
```

Controls:

- `↑` / `↓`: move
- `Enter`: select
- `Esc`: back
- `Ctrl+C`: quit

The current prototype can:

- open the native file picker through `zenity` when available;
- accept a GGUF path manually when the picker is unavailable or cancelled;
- scan common local model locations for `*.gguf` files larger than 50 MB;
- select a discovered artifact with arrow keys and Enter;
- copy the selected model instead of mutating the original;
- derive the output name as `<model-name> (VSTRX).gguf`;
- stream real copy progress, byte counts, source/output SHA-256 values, tensor counts, and Visitor record counts;
- invoke `core/visitor.py` to append the embedded controller and runtime payload;
- discover the bundled runtime, LM Studio-style backends, project builds, PATH runtimes, and system runtimes;
- install or restore the runtime graft in the selected dynamic llama.cpp runtime.

This is a terminal injector, not a chat client.
