# Opt-in Rust simulation kernels

The native library computes local density and flow fields. CrowdGuard loads it when `CROWDGUARD_RUST_SIM_LIBRARY` points to a compatible local binary. Use a build from this checkout. The Python engine owns simulation ticks, gate state, forecasting, camera fusion, and alerts.

## Windows verification

~~~powershell
Push-Location rust/crowdguard-sim
cargo test --locked
cargo build --locked --release
Pop-Location
.\.venv\Scripts\python.exe scripts\rust_sim_parity.py --library rust/crowdguard-sim/target/release/crowdguard_sim.dll --output runs/rust-sim-parity.json
.\.venv\Scripts\python.exe scripts\smoke_simulation.py --check-reference tests/fixtures/rust_api_reference.json
~~~

The replay compares a seeded simulation with gate controls and a camera replay with overlapping coverage and handoff. The transport check compares the default simulation server’s routes and WebSocket message shapes with the Python reference. Its `--fixture-port` option sends control commands to a disposable loopback instance.

For a local opt-in run, set `CROWDGUARD_RUST_SIM_LIBRARY` to the absolute DLL path and use the normal CrowdGuard launcher. Remove the environment variable before restarting to return to the Python kernels. On Linux the library is `libcrowdguard_sim.so`.
