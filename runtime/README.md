# Runtime graft

`vshim.cpp` is the Linux x86_64 `libllama` compatibility shim used to activate embedded Visitor records in dynamically linked llama.cpp runtimes.

## Build

Build llama.cpp first so the target `libllama` exists. Then provide the llama.cpp source checkout and the directory containing the real/backup library:

```bash
./runtime/build.sh /path/to/llama.cpp /path/to/runtime/lib /path/to/libllama-vstrx.so
```

The resulting payload can be embedded in a GGUF through `core/visitor.py` and installed through `core/visitor_graft.py`.

## Notes

- The shim exports only the small public C surface needed to observe model use.
- Other symbols resolve through the original `libllama`/runtime.
- It detects known public ABI layouts before marshaling by-value structs.
- It intentionally has no direct `libggml` or `libggml-base` dependency.
- Static llama.cpp executables are unsupported.
