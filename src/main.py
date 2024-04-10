"""
Main CFD simulation runner
TODO: refactor this mess, it's getting big
"""

import numpy as np
import argparse
import time
import sys
import os

# hack: need this for imports to work
sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from mesh import load_mesh
from boundary_conditions import BoundaryConditions
from turbulence import create_turbulence_model
from solver import NavierStokesSolver
from heat_transfer import HeatTransferSolver
from visualization import Visualizer
from parallel import MPIDecomposition, parallel_print

# debug flag
DEBUG = False


def run_simulation(config_file=None, use_parallel=False):
    """
    Main simulation loop
    """
    # Load configuration
    config = Config(config_file)
    
    print("=" * 60)
    print("Motor CFD 3D Simulation")
    print("=" * 60)
    print(f"Grid: {config.nx} x {config.ny} x {config.nz}")
    print(f"Domain: {config.Lx} x {config.Ly} x {config.Lz} m")
    print(f"Turbulence model: {config.turbulence_model}")
    print(f"Max iterations: {config.max_iter}")
    print("=" * 60)
    
    # Create mesh
    print("Creating mesh...")
    mesh = load_mesh(config)
    
    # debug print
    if DEBUG:
        print(f"DEBUG: mesh shape {mesh.x.shape}")
    
    # Initialize MPI (if requested)
    if use_parallel:
        mpi = MPIDecomposition(mesh, use_mpi=True)
        parallel_print(mpi, f"Running with {mpi.size} MPI processes")
    else:
        mpi = None
    
    # Create motor geometry
    solid_mask = mesh.create_motor_geometry(motor_radius=0.15, motor_height=0.3)
    print(f"Motor geometry created: {np.sum(solid_mask)} solid cells")
    
    # TODO: make radius configurable
    # motorRadius = 0.15  # old variable name, keeping for reference
    
    # Initialize boundary conditions
    bc = BoundaryConditions(mesh)
    
    # Initialize turbulence model
    print(f"Initializing {config.turbulence_model} turbulence model...")
    turbulence = create_turbulence_model(config, mesh)
    
    # Initialize Navier-Stokes solver
    print("Initializing Navier-Stokes solver...")
    solver = NavierStokesSolver(config, mesh, turbulence, bc)
    
    # Initialize heat transfer solver
    print("Initializing heat transfer solver...")
    heat_solver = HeatTransferSolver(config, mesh)
    
    # Initialize visualization
    vis = Visualizer(output_dir=config.output_dir)
    
    # temp variable for debugging (not used)
    init_time = time.time()
    
    # Time integration loop
    print("\nStarting time integration...")
    print("-" * 60)
    
    dt = config.dt
    max_iter = config.max_iter
    save_freq = config.save_freq
    
    start_time = time.time()
    
    for iteration in range(max_iter):
        # Solve flow field
        residual = solver.solve_timestep(dt, iteration)
        
        # Solve heat transfer
        heat_solver.solve_energy_equation(solver.u, solver.v, solver.w, dt, solid_mask)
        
        # Apply boundary conditions
        heat_solver.T = bc.apply_temperature_bc(heat_solver.T, solid_mask)
        
        # Print progress
        if iteration % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Iter {iteration:5d} | Residual: {residual:.2e} | "
                  f"Time: {elapsed:.1f}s | T_max: {np.max(heat_solver.T):.1f}K")
        
        # Save output
        if iteration % save_freq == 0:
            if mpi is None or mpi.is_root():
                print(f"Saving output at iteration {iteration}...")
                vis.save_vtk(mesh, solver, heat_solver, iteration)
        
        # Check convergence
        if residual < config.convergence_tol:
            print(f"\nConverged at iteration {iteration}!")
            print(f"Final residual: {residual:.2e}")
            break
    
    # Final output
    if mpi is None or mpi.is_root():
        print("\nSaving final results...")
        vis.save_vtk(mesh, solver, heat_solver, max_iter)
        
        # Plot convergence
        from visualization import plot_convergence
        plot_convergence(solver.residuals, f"{config.output_dir}/convergence.png")
    
    total_time = time.time() - start_time
    print("-" * 60)
    print(f"Simulation completed in {total_time:.2f} seconds")
    print(f"Results saved to: {config.output_dir}/")
    print("=" * 60)
    
    # Compute some statistics
    vel_mag = solver.get_velocity_magnitude()
    vorticity = solver.get_vorticity()
    
    print("\nFlow Statistics:")
    print(f"  Max velocity: {np.max(vel_mag):.3f} m/s")
    print(f"  Max vorticity: {np.max(vorticity):.3f} 1/s")
    print(f"  Max temperature: {np.max(heat_solver.T):.2f} K")
    print(f"  Min temperature: {np.min(heat_solver.T):.2f} K")
    
    # Reynolds number
    U_ref = np.max(vel_mag)
    L_ref = config.Lx
    Re = config.get_reynolds_number(U_ref, L_ref)
    print(f"  Reynolds number: {Re:.1f}")
    
    return solver, heat_solver, mesh


def main():
    """Parse arguments and run simulation"""
    parser = argparse.ArgumentParser(description='Motor CFD 3D Simulation')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file (YAML)')
    parser.add_argument('--parallel', action='store_true',
                        help='Use MPI parallelization')
    parser.add_argument('--nx', type=int, default=None,
                        help='Number of cells in x direction')
    parser.add_argument('--ny', type=int, default=None,
                        help='Number of cells in y direction')
    parser.add_argument('--nz', type=int, default=None,
                        help='Number of cells in z direction')
    
    args = parser.parse_args()
    
    # Override config with command line args
    config = Config(args.config)
    if args.nx:
        config.nx = args.nx
    if args.ny:
        config.ny = args.ny
    if args.nz:
        config.nz = args.nz
    
    # Save config back (hack to make it accessible)
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml
        yaml.dump(config.__dict__, f)
        temp_config_file = f.name
    
    try:
        solver, heat_solver, mesh = run_simulation(temp_config_file, args.parallel)
    finally:
        os.unlink(temp_config_file)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
