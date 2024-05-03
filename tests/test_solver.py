"""
Tests for CFD solver
TODO: add more tests, coverage is low
Basic functionality tests - not comprehensive
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from config import Config
from mesh import load_mesh, CartesianMesh
from boundary_conditions import BoundaryConditions
from turbulence import KEpsilonModel, LESModel, create_turbulence_model
from solver import NavierStokesSolver
from heat_transfer import HeatTransferSolver

# debug
TEST_DEBUG = False


def test_mesh_creation():
    """Test mesh generation"""
    mesh = CartesianMesh(10, 10, 10, 1.0, 1.0, 1.0)
    
    assert mesh.nx == 10
    assert mesh.ny == 10
    assert mesh.nz == 10
    assert mesh.dx == 0.1
    
    # Check cell centers
    X, Y, Z = mesh.get_cell_centers()
    assert X.shape == (10, 10, 10)
    
    print("✓ Mesh creation test passed")


def test_motor_geometry():
    """Test motor geometry creation"""
    mesh = CartesianMesh(20, 20, 30, 1.0, 1.0, 1.5)
    solid = mesh.create_motor_geometry(0.2, 0.5)
    
    assert solid.shape == (20, 20, 30)
    assert np.sum(solid) > 0  # some cells should be solid
    
    print("✓ Motor geometry test passed")


def test_config():
    """Test configuration loading"""
    config = Config()
    
    assert config.nx == 50
    assert config.rho > 0
    assert config.mu > 0
    
    # Reynolds number
    Re = config.get_reynolds_number(10.0, 1.0)
    assert Re > 0
    
    print("✓ Configuration test passed")


def test_k_epsilon_model():
    """Test k-epsilon turbulence model"""
    config = Config()
    config.turbulence_model = 'k-epsilon'
    mesh = CartesianMesh(10, 10, 10, 1.0, 1.0, 1.0)
    
    model = KEpsilonModel(config, mesh)
    
    # Check initialization
    assert model.k.shape == (10, 10, 10)
    assert model.epsilon.shape == (10, 10, 10)
    assert np.all(model.k > 0)
    
    # Compute turbulent viscosity
    u = np.ones((10, 10, 10)) * 5.0
    v = np.zeros((10, 10, 10))
    w = np.zeros((10, 10, 10))
    
    mu_t = model.compute_turbulent_viscosity(u, v, w)
    assert mu_t.shape == (10, 10, 10)
    
    print("✓ k-epsilon model test passed")


def test_les_model():
    """Test LES turbulence model"""
    config = Config()
    config.turbulence_model = 'LES'
    mesh = CartesianMesh(10, 10, 10, 1.0, 1.0, 1.0)
    
    model = LESModel(config, mesh)
    
    u = np.random.rand(10, 10, 10) * 2.0
    v = np.random.rand(10, 10, 10) * 2.0
    w = np.random.rand(10, 10, 10) * 2.0
    
    mu_sgs = model.compute_turbulent_viscosity(u, v, w)
    assert mu_sgs.shape == (10, 10, 10)
    assert np.all(mu_sgs >= 0)
    
    print("✓ LES model test passed")


def test_boundary_conditions():
    """Test boundary condition application"""
    mesh = CartesianMesh(10, 10, 10, 1.0, 1.0, 1.0)
    bc = BoundaryConditions(mesh)
    
    u = np.ones((10, 10, 10))
    v = np.ones((10, 10, 10))
    w = np.ones((10, 10, 10))
    
    u, v, w = bc.apply_velocity_bc(u, v, w)
    
    # Check wall BC (should be zero)
    assert u[0, 0, 0] == 0.0
    assert v[0, 0, 0] == 0.0
    
    print("✓ Boundary conditions test passed")


def test_heat_solver():
    """Test heat transfer solver"""
    config = Config()
    mesh = CartesianMesh(10, 10, 10, 1.0, 1.0, 1.0)
    
    heat_solver = HeatTransferSolver(config, mesh)
    
    assert heat_solver.T.shape == (10, 10, 10)
    assert np.all(heat_solver.T > 0)  # temperature should be positive
    
    # Solve one step
    u = np.ones((10, 10, 10)) * 1.0
    v = np.zeros((10, 10, 10))
    w = np.zeros((10, 10, 10))
    
    T = heat_solver.solve_energy_equation(u, v, w, 0.001)
    assert T.shape == (10, 10, 10)
    
    print("✓ Heat solver test passed")


def test_navier_stokes_solver():
    """Test Navier-Stokes solver initialization"""
    config = Config()
    config.nx = 10
    config.ny = 10
    config.nz = 10
    
    mesh = load_mesh(config)
    turbulence = create_turbulence_model(config, mesh)
    bc = BoundaryConditions(mesh)
    
    solver = NavierStokesSolver(config, mesh, turbulence, bc)
    
    assert solver.u.shape == (10, 10, 10)
    assert solver.v.shape == (10, 10, 10)
    assert solver.w.shape == (10, 10, 10)
    assert solver.p.shape == (10, 10, 10)
    
    print("✓ Navier-Stokes solver test passed")


def test_solver_timestep():
    """Test solver timestep execution"""
    config = Config()
    config.nx = 15
    config.ny = 15
    config.nz = 15
    config.dt = 0.001
    
    mesh = load_mesh(config)
    turbulence = create_turbulence_model(config, mesh)
    bc = BoundaryConditions(mesh)
    solver = NavierStokesSolver(config, mesh, turbulence, bc)
    
    # Run a few timesteps
    for i in range(3):
        residual = solver.solve_timestep(config.dt, i)
        assert residual >= 0
        assert not np.isnan(residual)
    
    print("✓ Solver timestep test passed")


def run_all_tests():
    """Run all tests"""
    print("Running CFD Solver Tests")
    print("=" * 50)
    
    test_mesh_creation()
    test_motor_geometry()
    test_config()
    test_k_epsilon_model()
    test_les_model()
    test_boundary_conditions()
    test_heat_solver()
    test_navier_stokes_solver()
    test_solver_timestep()
    
    print("=" * 50)
    print("All tests passed! ✓")


if __name__ == '__main__':
    run_all_tests()
