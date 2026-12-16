# Whisper — agent notes

- The Rust side is zero-dependency; the ONE external component is whisper.cpp, and it is never committed. It is pinned in pins.txt, fetched + SHA-256-verified by fetch.sh / fetch.ps1 into vendor/ (gitignored), and built as static libraries by build.rs via CMake. Bump = version + hash together in pins.txt, then re-run the e2e proof.
- Two build modes are both first-class: engine-absent (fresh checkout — FFI compiles, unit tests pass, engine calls return WS_ERR_NOT_SUPPORTED) and engine-present. The WinDevKit gate must stay green in engine-absent mode; never make the host gate depend on the ~90 MB source+model download.
- The whisper.h struct mirrors in src/engine.rs (WhisperContextParams / WhisperFullParams) are ABI-locked by compile-time size/offset assertions probed from the pinned header with a C program. If a whisper.cpp bump trips them, re-probe with the C compiler and update deliberately — never silence the asserts.
- CMake config is load-bearing: GGML_NATIVE=OFF (the DLL must run on machines other than the builder), GGML_OPENMP=OFF (no libgomp/vcomp runtime dependency; ggml's own threadpool instead), BUILD_SHARED_LIBS=OFF, PIC on. build.rs only builds the engine when host == target; Windows linking is proven by CI (ci.yml), whose e2e step transcribes the JFK sample with the pinned tiny.en model and asserts "fellow Americans".
- Deviations from the sibling DLLs, both deliberate: (a) the release profile does NOT set panic = "abort" — every FFI entry point guards with catch_unwind and the guard only works when panics unwind to the boundary; (b) error code 3 is ERR_NOT_FOUND per the shared win-common 0–6 convention (CrashKit's 3 = NOT_INSTALLED is the documented odd one out, not this crate).
- Model files are user-supplied ggml binaries; never commit one. The tiny.en model in pins.txt is a TEST FIXTURE only (the e2e proof), not a runtime dependency.
- Claims discipline (SQLiteSuperBuild rule): the README's feature list must not exceed what the tests check. The e2e test checks one English clip with tiny.en; do not claim language coverage, accuracy figures, or speed numbers that nothing measures.

<!-- toolbox-contract:begin -->
## Toolbox handoff

Use the [shared Toolbox guide](https://github.com/SeanShaffer88/aitools/blob/main/docs/LOCAL-TOOLBOX.md) before planning a build, test, package check, or release check. Use the project's own instructions and pinned tool versions first.

- On a configured Windows workbench, run the local Toolbox status check and use the relevant Headroom preflight before a large job. For GateRunner, preview the project gate, review its commands and checkout, then run the reviewed gate. Without the workbench, use the same repository-native commands and report which Toolbox checks were not run.
- Delegate only named, reviewed checks. Pass the checkout and revision, the files or fixture, the expected result, and the evidence to return. Use Toolbox handoff for supported offline evidence checks. Do not give another worker release, publish, credential, or cleanup authority through a handoff.
- Reuse PublishPilot for release-file verification, PortableProfiles for portable launcher checks, and the project's documented tools for native tests. A helper result is evidence for that check only; it cannot waive any required project or release gate.
<!-- toolbox-contract:end -->
