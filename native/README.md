# dopgeo-native

Optional CPU kernels for the [dopgeo](../README.md) Python package. The Python reference implementation remains available on a CPU-only host. CUDA is independent of this extension.

## Scope

| Export | Responsibility | Compatibility check |
|---|---|---|
| `ridge_path` | Decode the pitch and velocity path with a drift-change penalty. The heavy loop releases the interpreter after copying its input. | Preserve boundary behavior and the first winning state in ties. |
| `gather` | Convert double-precision frequencies to bins, reject invalid bins and gather power and counts. | Round half to even. NumPy performs the final sum in the original order. |

Python owns I/O, model parameters, decision thresholds and results. [The binding](src/lib.rs) validates shapes, caps allocations and exports `API_VERSION = 1`. The crate forbids unsafe Rust in its own code. Packaging uses the CPython 3.10 stable ABI. Wheels still depend on OS, CPU architecture and platform compatibility tags.

## Build and test

From the repository root on Linux, use a Rust toolchain with rustfmt and Clippy, uv and maturin. The tested compiler was Rust 1.100.1. See [Cargo.toml](Cargo.toml) for the declared minimum.

```bash
make setup-locked
uv tool install maturin==1.16.0
export PATH="$(uv tool dir --bin):$PATH"
make native-check
.venv/bin/dopgeo doctor --require native
```

The target builds with [Cargo.lock](Cargo.lock), installs a wheel under `.venv`, and compares the extension against NumPy. A later exact `uv sync` may remove the extra wheel. Install it last, or run the installed executable directly.

| Environment | Behavior |
|---|---|
| `DOPGEO_NATIVE=auto` | Load a compatible extension if installed. A missing module falls back to NumPy. |
| `DOPGEO_NATIVE=off` | Force the Python/NumPy path. |
| `DOPGEO_NATIVE=on` | Require the extension when a native path is requested. Use `doctor --require native` for preflight. |

An incompatible ABI or broken dependency should surface as an error. Fix the wheel or explicitly select `off`. A supported extension can still delegate oversized or incompatible arrays to NumPy. If a change touches ties, rounding or allocation, extend [parity tests](../tests/test_native.py) and repeat the [same-input comparison](../experiments/paired/runtime_bench.py).
