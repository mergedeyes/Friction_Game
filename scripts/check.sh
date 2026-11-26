#!/bin/sh
# Run this after any change to the physics or the simulation. It takes about eleven minutes.
# Most tests exist because that behaviour really was wrong at some point. tests/physics.rs checks
# the CPU solver, tests/gpu.rs the GPU solver the game runs on, and the lab comparison prints
# simulated values against references for both.
cd "$(dirname "$0")/.." || exit 1
status=0
cargo test --release --no-fail-fast || status=1
cargo run --release --example validate || status=1
[ "$status" -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit "$status"
