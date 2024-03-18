"""
Configuration module for CFD simulation
Loads settings from YAML files and provides defaults
"""

import os
import yaml


class Config:
    """Configuration handler for CFD simulations"""
    
    def __init__(self, config_file=None):
        # Default values
        self.nx = 50
        self.ny = 50
        self.nz = 50
        self.Lx = 1.0
        self.Ly = 1.0
        self.Lz = 1.0
        
        # Physical properties
        self.rho = 1.225  # air density kg/m³
        self.mu = 1.8e-5  # dynamic viscosity
        self.Cp = 1005.0  # specific heat J/(kg·K)
        self.k_thermal = 0.026  # thermal conductivity W/(m·K)
        
        # Simulation parameters
        self.dt = 0.001
        self.max_iter = 1000
        self.convergence_tol = 1e-5
        
        # Turbulence model: 'k-epsilon' or 'LES'
        self.turbulence_model = 'k-epsilon'
        
        # Solver settings
        self.alpha_p = 0.3  # pressure under-relaxation
        self.alpha_u = 0.7  # velocity under-relaxation
        
        # Output
        self.output_dir = 'results'
        self.save_freq = 10
        
        if config_file:
            self.load_from_file(config_file)
    
    def load_from_file(self, filename):
        """Load configuration from YAML file"""
        if not os.path.exists(filename):
            print(f"Warning: config file {filename} not found, using defaults")
            return
        
        with open(filename, 'r') as f:
            config_data = yaml.safe_load(f)
        
        # Update attributes from file
        for key, value in config_data.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def get_reynolds_number(self, U_ref, L_ref):
        """Calculate Reynolds number"""
        nu = self.mu / self.rho
        return U_ref * L_ref / nu
    
    def get_dx(self):
        return self.Lx / self.nx
    
    def get_dy(self):
        return self.Ly / self.ny
    
    def get_dz(self):
        return self.Lz / self.nz
