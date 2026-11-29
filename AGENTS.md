# Agent guide

Rules for AI agents (and humans) changing this repository.

## Contracts that must not drift

- **Capture format** ([docs/FORMAT.md](docs/FORMAT.md)): the C++ writer (`core/src/capture.cpp`), the Python writer/reader (`python/holoscan_core/mcapio.py`) and the app must agree byte for byte; `python/tests/test_capture_io.py` checks it. Never move an existing field; add fields in the reserved bytes or a new schema version.
- **App intents and report** (`holoscan_core.report/1`): the app (`android/app/src/main/java/io/github/foadsf/holoscan/`) and its twin model (`python/holoscan_core/twin_app.py`) take the same extras, write the same file names and report fields, and use the same default parameters (except the twin's render size). Change both in the same commit.
- **Units, frames and gates** ([docs/UNITS.md](docs/UNITS.md)): the gates were fixed before the first evaluated run. Do not relax them to make a result pass; fix the cause or report the failure.

## Testing against the twin

- Start the twin with `sim3d twin up`, then target it explicitly: `--serial 127.0.0.1:5600` or `adb -s 127.0.0.1:5600`. A physical phone may be attached at the same time.
- Check which device you are on: `adb shell getprop ro.sim3d.twin` prints `1` only on the twin.
- Twin results go to `results-twin/` and carry a `sim3d_twin` key. Never present a twin result as a phone measurement.
- Never commit device serials, IMEIs, MAC addresses or account data.

## Checks before committing

```sh
cmake -S core -B build/core -DHOLOSCAN_CORE_VULKAN=OFF && cmake --build build/core --config Release && ctest --test-dir build/core -C Release
ruff check --select F,E9 python
python -m pytest -q python/tests -m "not twin"
cd android && ./gradlew assembleDebug        # when android/ changed
cd lean && lake build                        # when lean/ changed
```

For the Vulkan backend, run the parity test on a real or software driver (`vulkan.yml` does it on lavapipe). A skipped parity test counts as a failure.

## Style

- C++17, no exceptions across the C ABI, no dependencies in `core/`.
- Java for the app (no Kotlin, no AndroidX); keep minSdk 21 working: guard newer APIs with `Build.VERSION.SDK_INT` (Java) or `__builtin_available` (NDK).
- Python ≥ 3.10, numpy/scipy/OpenCV only; type hints where practical; line length 120.
- Docs: one paragraph per line in Markdown.
