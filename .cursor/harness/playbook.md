# Harness playbook

- id: subject
  desc: Install a torchfits wheel before benches or parity tests (pixi run subject, or subject-local to build one from ../torchfits with that checkout's own pixi env). pixi run dev installs this package with --no-deps. This repo carries no CFITSIO source.

- id: local-bench-env
  desc: Local bench tasks run in the default Pixi env. Comparators are already dependencies. Do not recreate a torchfits bench-all env or bench-gpu-install here.

- id: source-probes
  desc: Tests that read torchfits cpp_src, extern/cfitsio, or tests/cpp stay in the torchfits repo.

- id: canfar-wheel
  desc: CANFAR bench, verify and lane sessions clone this repo and pip-install a torchfits wheel. The test matrix (scripts/launch_canfar_matrix_tests.sh) is the exception: it builds a torchfits checkout per CPython and device and runs torchfits' own suite (TORCHFITS_MT_SUITE=torchfits by default); the lanes' real-data lane builds torchfits' dev env in its checkout for torchfits' own real-data tests. See .cursor/harness/canfar-test-matrix.md.

- id: canfar-lanes
  desc: The lane suite (scripts/launch_canfar_all_lanes.sh) covers what the matrix does not: corpus gates, replays, contracts, surface, coverage, examples, real data, the four CPU benchmarks, the MegaCam benches, the direct CFITSIO bench and the GPU lanes. Data lives under TORCHFITS_DATA_ROOT (/scratch by default, per-session on these runs). See .cursor/harness/canfar-lanes.md.

- id: canfar-oracle-needs-zlib
  desc: The pure-CFITSIO oracle and the direct microbench both need zlib headers and a vendored extern/cfitsio, neither of which the image or a fresh clone has. Without them the oracle tests skip, and a skip is reported as a pass. The lane builds zlib into scratch, runs extern/vendor.sh in the checkout, and fails if the oracle cannot be built.
