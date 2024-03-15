# Motor CFD 3D 🌀

3D CFD simulation for motor cooling analysis. Built this to understand airflow and heat transfer around electric motors - was working on an EV project and needed to simulate cooling performance.

## What it does

Solves 3D Navier-Stokes with turbulence (k-ε or LES) to simulate airflow around motor geometries. Also does heat transfer for temperature distribution. Uses MPI so it doesn't take forever to run.

## Quick Start ⚡

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run basic sim
python src/main.py --config examples/config_motor.yaml

# Run with MPI (4 procs)
mpirun -np 4 python src/main.py --config examples/config_motor.yaml --parallel
```

## Features

- 3D Navier-Stokes solver (SIMPLE algorithm)
- Turbulence: k-epsilon and LES
- Heat transfer solver
- MPI parallelization 🚀
- VTK output for Paraview
- Configurable BCs

## Architecture

Staggered grid with pressure correction. Flow first, then temperature. Turbulence either RANS (k-epsilon) or LES.

```
Solver Loop:
  1. Solve momentum (u, v, w)
  2. Pressure correction (SIMPLE)
  3. Update turbulence
  4. Solve energy (T)
  5. Apply BCs
  6. Check convergence
```

## Requirements

- Python 3.8+
- NumPy, SciPy
- MPI4Py
- Matplotlib
- VTK
- PyYAML

## Usage

Check `examples/motor_simulation.py` for example. Modify `config_motor.yaml` to change simulation paramters (typo intentional, always mess this up).

## TODO

- Adaptive mesh refinement (AMR) - started but not finished
- k-omega SST turbulence model
- Better convergence criteria
- GPU acceleration with CuPy
- Fix memory leak in long sims
- Add restart from checkpoint
- More tests (coverage is like 40% maybe)

## Notes

k-epsilon works decent but struggles with separated flows. LES is more accurate but slower. Heat transfer uses Boussinesq approx which breaks at high temp gradients.

Based on Ferziger & Peric's book with mods. SIMPLE algorithm was harder than expected to get stable - lots of late nights debugging.

## Performance

On 100x100x100 grid with 4 MPI:
- k-epsilon: ~30s per timestep
- LES: ~2min per timestep

Scales ok up to 16 cores, then communication overhead dominates.
