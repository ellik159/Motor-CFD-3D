"""
Example motor simulation
Demonstrates how to use the CFD solver for motor cooling analysis
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from config import Config
from mesh import load_mesh
from boundary_conditions import BoundaryConditions
from turbulence import create_turbulence_model
from solver import NavierStokesSolver
from heat_transfer import HeatTransferSolver
from visualization import Visualizer, plot_slice, plot_velocity_vectors
import numpy as np


def motor_cooling_simulation():
    """
    Simulate airflow and heat transfer around an electric motor
    Motor is simplified as a cylinder generating heat
    """
    print("Motor Cooling Simulation Example")
    print("=" * 50)
    
    # Load config
    config_file = os.path.join(os.path.dirname(__file__), 'config_motor.yaml')
    config = Config(config_file)
    
    # Reduce grid for faster example
    config.nx = 30
    config.ny = 30
    config.nz = 40
    config.max_iter = 200
    
    # Create mesh
    mesh = load_mesh(config)
    print(f"Mesh: {mesh.nx} x {mesh.ny} x {mesh.nz}")
    
    # Motor geometry (cylinder in center)
    motor_radius = 0.12  # 12 cm radius
    motor_height = 0.25  # 25 cm height
    solid_mask = mesh.create_motor_geometry(motor_radius, motor_height)
    
    print(f"Motor cells: {np.sum(solid_mask)}")
    
    # Setup simulation
    bc = BoundaryConditions(mesh)
    
    # Inlet velocity from top (cooling air)
    bc.bc_values['w']['top'] = -3.0  # 3 m/s downward
    
    turbulence = create_turbulence_model(config, mesh)
    solver = NavierStokesSolver(config, mesh, turbulence, bc)
    heat_solver = HeatTransferSolver(config, mesh)
    
    # Visualizer
    vis = Visualizer(output_dir='motor_results')
    
    # Run simulation
    print("\nRunning simulation...")
    dt = config.dt
    
    for iteration in range(config.max_iter):
        # Flow solver
        residual = solver.solve_timestep(dt, iteration)
        
        # Heat transfer with motor heat generation
        heat_solver.solve_energy_equation(solver.u, solver.v, solver.w, dt, solid_mask)
        heat_solver.T = bc.apply_temperature_bc(heat_solver.T, solid_mask)
        
        if iteration % 20 == 0:
            print(f"Iter {iteration:4d} | Residual: {residual:.2e} | "
                  f"T_max: {np.max(heat_solver.T):.1f}K")
            
            # Save output
            vis.save_vtk(mesh, solver, heat_solver, iteration)
        
        if residual < config.convergence_tol:
            print(f"Converged at iteration {iteration}")
            break
    
    # Post-process
    print("\nPost-processing...")
    
    # Velocity field
    vel_mag = solver.get_velocity_magnitude()
    print(f"Max velocity: {np.max(vel_mag):.2f} m/s")
    
    # Temperature distribution
    T_motor = heat_solver.T[solid_mask]
    print(f"Motor temperature: {np.mean(T_motor):.1f} ± {np.std(T_motor):.1f} K")
    
    # Save plots
    plot_slice(mesh, vel_mag, 'y', 0.5, 'Velocity Magnitude', 
               'motor_results/velocity_xz.png')
    plot_slice(mesh, heat_solver.T, 'y', 0.5, 'Temperature', 
               'motor_results/temperature_xz.png')
    
    plot_velocity_vectors(mesh, solver.u, solver.v, solver.w, 'y', 0.5,
                          'motor_results/velocity_vectors.png')
    
    print("\nResults saved to motor_results/")
    print("Open VTK files in Paraview for 3D visualization")
    
    return solver, heat_solver


if __name__ == '__main__':
    motor_cooling_simulation()
