# CLAUDE.md

## Project
University Part IV GDP: online estimation and reinforcement-learning-based control for unsteady aerodynamic systems hit by large-amplitude gusts. Goal: detect disturbances from surface pressure sensors on a 3D delta wing model (~50 taps), estimate unsteady forces, and synthesise controllers that hold a desired aerodynamic performance (e.g. zero pitching moment) during gust encounters.

## Modelling approach
Combine Physics Augmented Auto Encoders (PA-AE), LSTM networks and RL to control the wing in extreme aerodynamic conditions.

RL is SAC only, with one policy (`SquashedGaussianPolicy` in `src/ml/policy.py`). Only the environment is selectable in a run config. Don't add an algorithm or policy choice back.

## Code structure
- Python is the main language (`main.py`, Python >= 3.14, managed with uv; `pyproject.toml` / `uv.lock`).
- `ruststuff/` is a Rust backend compiled into a Python module with maturin. It holds performance-critical code while keeping access to Python libraries. Type stubs live in `ruststuff.pyi`; keep them in sync with the Rust API.
- `ruststuff` is installed from the wheel in `ruststuff/target/wheels/`, so rebuild the wheel after changing Rust code.
- `src/cfd/` is the CFD pipeline (geometry, meshing, solving on Iridis), with `postpro/` for downloaded runs and `paraview_scripts/` (run with pvpython/pvbatch, not the venv). `hpc/` holds the Iridis job scripts. `src/data/cfd.py` extracts CFD results to Parquet. See `docs/cfd.md`.
- Wing and rig numbers live in `CONFIG.rig` (`src/config.py`).
- `src/hw/tunnel/` is the wind tunnel test: run plan, actuator schedules, devices (alpha stand, PCB, DAQ) and the open-loop recorder; the UI tab is `src/ui/tabs/tunnel_tab.py` and the readers are in `src/data/tunnel.py`. The day folder layout is in `src/hw/tunnel/day.py`.

## Libraries
Use these, and don't substitute alternatives:
- Polars (not Pandas)
- qtpy (any custom UI)
- PyTorch
- ruststuff (custom Rust backend)
- Matplotlib (one-off plotting only)
- Pydantic (serialisable, safe typing)

## Rules
- All Python code must be fully type hinted.
- Use Polars, never Pandas.
- Put performance-critical code in the Rust backend rather than slow Python loops.
- Ask before adding new dependencies.
- Keep UI and functionality separate. Functional code (`src/ml/`, `src/hw/`, `src/data/`, `src/cfd/`) never imports Qt. UI code (`src/ui/`) only displays results and launches functional code; it holds no logic of its own.
- Settings and constants live with the functional code they belong to (module constants, configs, function defaults). The UI only sets a value when it has a widget for exactly that setting (e.g. the shared-folder box). Otherwise it passes the functional module's own value through, so there is one obvious place each constant comes from.
