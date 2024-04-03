"""
Boundary conditions module
Handles different BC types for velocity, pressure, temperature
"""

import numpy as np


class BoundaryConditions:
    """Manages boundary conditions for CFD domain"""
    
    def __init__(self, mesh):
        self.mesh = mesh
        self.nx = mesh.nx
        self.ny = mesh.ny
        self.nz = mesh.nz
        
        # BC types: 'dirichlet', 'neumann', 'wall', 'inlet', 'outlet'
        self.bc_types = {
            'u': {'west': 'wall', 'east': 'outlet', 'south': 'wall', 
                  'north': 'wall', 'bottom': 'wall', 'top': 'inlet'},
            'v': {'west': 'wall', 'east': 'outlet', 'south': 'wall',
                  'north': 'wall', 'bottom': 'wall', 'top': 'inlet'},
            'w': {'west': 'wall', 'east': 'outlet', 'south': 'wall',
                  'north': 'wall', 'bottom': 'wall', 'top': 'inlet'},
            'p': {'west': 'neumann', 'east': 'dirichlet', 'south': 'neumann',
                  'north': 'neumann', 'bottom': 'neumann', 'top': 'neumann'},
            'T': {'west': 'neumann', 'east': 'neumann', 'south': 'neumann',
                  'north': 'neumann', 'bottom': 'neumann', 'top': 'dirichlet'},
        }
        
        # BC values
        self.bc_values = {
            'u': {'top': 0.0},  # inlet velocity
            'v': {'top': 0.0},
            'w': {'top': -5.0},  # inlet flow downward
            'p': {'east': 0.0},  # reference pressure
            'T': {'top': 293.15},  # inlet temperature K
        }
    
    def apply_velocity_bc(self, u, v, w):
        """Apply boundary conditions to velocity field"""
        # Top inlet (z = Lz)
        u[:, :, -1] = self.bc_values['u']['top']
        v[:, :, -1] = self.bc_values['v']['top']
        w[:, :, -1] = self.bc_values['w']['top']
        
        # Bottom wall (z = 0)
        u[:, :, 0] = 0.0
        v[:, :, 0] = 0.0
        w[:, :, 0] = 0.0
        
        # Side walls
        u[0, :, :] = 0.0
        u[-1, :, :] = 0.0
        v[:, 0, :] = 0.0
        v[:, -1, :] = 0.0
        
        # Outlet (east, x = Lx) - zero gradient
        u[-1, :, :] = u[-2, :, :]
        v[-1, :, :] = v[-2, :, :]
        w[-1, :, :] = w[-2, :, :]
        
        return u, v, w
    
    def apply_pressure_bc(self, p):
        """Apply boundary conditions to pressure field"""
        # Outlet pressure (reference)
        p[-1, :, :] = self.bc_values['p']['east']
        
        # Neumann BC on other faces (zero gradient)
        p[0, :, :] = p[1, :, :]
        p[:, 0, :] = p[:, 1, :]
        p[:, -1, :] = p[:, -2, :]
        p[:, :, 0] = p[:, :, 1]
        p[:, :, -1] = p[:, :, -2]
        
        return p
    
    def apply_temperature_bc(self, T, solid_mask=None):
        """Apply boundary conditions to temperature field"""
        # Inlet temperature
        T[:, :, -1] = self.bc_values['T']['top']
        
        # Adiabatic walls (zero gradient)
        T[0, :, :] = T[1, :, :]
        T[-1, :, :] = T[-2, :, :]
        T[:, 0, :] = T[:, 1, :]
        T[:, -1, :] = T[:, -2, :]
        T[:, :, 0] = T[:, :, 1]
        
        # Heat source in solid (motor)
        if solid_mask is not None:
            # Motor generates heat - simplified model
            heat_gen = 1000.0  # W/m³
            T[solid_mask] += heat_gen * 0.001  # crude approximation
        
        return T
    
    def apply_wall_function(self, u, v, w, k, epsilon, y_plus=30):
        """
        Apply wall functions for turbulence
        This is a simplified version, not fully accurate
        """
        # TODO: implement proper wall functions
        # For now just set turbulent quantities near walls
        
        # Bottom wall
        k[:, :, 0] = 1e-6
        epsilon[:, :, 0] = 1e-6
        
        return k, epsilon
