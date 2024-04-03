"""
Turbulence models: k-epsilon and LES
Based on standard models from turbulence textbooks
"""

import numpy as np
from scipy import ndimage


class TurbulenceModel:
    """Base class for turbulence models"""
    
    def __init__(self, config, mesh):
        self.config = config
        self.mesh = mesh
        self.model_type = config.turbulence_model
    
    def compute_turbulent_viscosity(self, u, v, w, **kwargs):
        """Compute turbulent viscosity - implemented by subclasses"""
        raise NotImplementedError


class KEpsilonModel(TurbulenceModel):
    """
    Standard k-epsilon turbulence model
    Two-equation RANS model
    """
    
    def __init__(self, config, mesh):
        super().__init__(config, mesh)
        
        # Model constants (standard k-epsilon)
        self.C_mu = 0.09
        self.C_1 = 1.44
        self.C_2 = 1.92
        self.sigma_k = 1.0
        self.sigma_eps = 1.3
        
        # Initialize turbulent quantities
        nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
        self.k = np.ones((nx, ny, nz)) * 0.01  # turbulent kinetic energy
        self.epsilon = np.ones((nx, ny, nz)) * 0.001  # dissipation rate
        
        # Turbulent viscosity
        self.mu_t = np.zeros((nx, ny, nz))
    
    def compute_turbulent_viscosity(self, u, v, w, k=None, epsilon=None):
        """Calculate turbulent viscosity: mu_t = rho * C_mu * k^2 / epsilon"""
        if k is None:
            k = self.k
        if epsilon is None:
            epsilon = self.epsilon
        
        # Avoid division by zero
        epsilon_safe = np.maximum(epsilon, 1e-10)
        
        self.mu_t = self.config.rho * self.C_mu * k**2 / epsilon_safe
        
        return self.mu_t
    
    def solve_k_equation(self, u, v, w, dt):
        """
        Solve transport equation for k
        dk/dt + U·∇k = ∇·[(ν + νt/σk)∇k] + Pk - ε
        """
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        # Production term (simplified)
        Pk = self.compute_production(u, v, w)
        
        # Diffusion (simplified central difference)
        nu = self.config.mu / self.config.rho
        nu_eff = nu + self.mu_t / (self.config.rho * self.sigma_k)
        
        # Explicit time stepping (not great but works)
        k_new = self.k.copy()
        
        # Convection + diffusion + source
        # This is super simplified, should use proper discretization
        laplacian_k = (
            (np.roll(self.k, 1, axis=0) - 2*self.k + np.roll(self.k, -1, axis=0)) / dx**2 +
            (np.roll(self.k, 1, axis=1) - 2*self.k + np.roll(self.k, -1, axis=1)) / dy**2 +
            (np.roll(self.k, 1, axis=2) - 2*self.k + np.roll(self.k, -1, axis=2)) / dz**2
        )
        
        k_new = self.k + dt * (nu_eff[1:-1, 1:-1, 1:-1] * laplacian_k[1:-1, 1:-1, 1:-1] + 
                                Pk[1:-1, 1:-1, 1:-1] - self.epsilon[1:-1, 1:-1, 1:-1])
        
        # Ensure positivity
        k_new = np.maximum(k_new, 1e-10)
        self.k = k_new
        
        return self.k
    
    def solve_epsilon_equation(self, u, v, w, dt):
        """
        Solve transport equation for epsilon
        dε/dt + U·∇ε = ∇·[(ν + νt/σε)∇ε] + C1(ε/k)Pk - C2(ε²/k)
        """
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        Pk = self.compute_production(u, v, w)
        
        nu = self.config.mu / self.config.rho
        nu_eff = nu + self.mu_t / (self.config.rho * self.sigma_eps)
        
        # Avoid division by zero
        k_safe = np.maximum(self.k, 1e-10)
        
        # Simplified explicit update
        eps_new = self.epsilon.copy()
        
        laplacian_eps = (
            (np.roll(self.epsilon, 1, axis=0) - 2*self.epsilon + np.roll(self.epsilon, -1, axis=0)) / dx**2 +
            (np.roll(self.epsilon, 1, axis=1) - 2*self.epsilon + np.roll(self.epsilon, -1, axis=1)) / dy**2 +
            (np.roll(self.epsilon, 1, axis=2) - 2*self.epsilon + np.roll(self.epsilon, -1, axis=2)) / dz**2
        )
        
        source = (self.C_1 * self.epsilon / k_safe * Pk - 
                  self.C_2 * self.epsilon**2 / k_safe)
        
        eps_new[1:-1, 1:-1, 1:-1] = (self.epsilon[1:-1, 1:-1, 1:-1] + 
                                      dt * (nu_eff[1:-1, 1:-1, 1:-1] * laplacian_eps[1:-1, 1:-1, 1:-1] + 
                                            source[1:-1, 1:-1, 1:-1]))
        
        eps_new = np.maximum(eps_new, 1e-10)
        self.epsilon = eps_new
        
        return self.epsilon
    
    def compute_production(self, u, v, w):
        """
        Compute production term Pk
        Pk = μt * S^2 where S is strain rate magnitude
        """
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        # Velocity gradients (central difference)
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        dudz = (np.roll(u, -1, axis=2) - np.roll(u, 1, axis=2)) / (2*dz)
        
        dvdx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        dvdz = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2*dz)
        
        dwdx = (np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0)) / (2*dx)
        dwdy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) / (2*dy)
        dwdz = (np.roll(w, -1, axis=2) - np.roll(w, 1, axis=2)) / (2*dz)
        
        # Strain rate magnitude squared
        S_squared = (2*dudx**2 + 2*dvdy**2 + 2*dwdz**2 + 
                     (dudy + dvdx)**2 + (dudz + dwdx)**2 + (dvdz + dwdy)**2)
        
        Pk = self.mu_t * S_squared / self.config.rho
        
        return Pk


class LESModel(TurbulenceModel):
    """
    Large Eddy Simulation with Smagorinsky subgrid model
    """
    
    def __init__(self, config, mesh):
        super().__init__(config, mesh)
        
        # Smagorinsky constant
        self.Cs = 0.17
        
        # Filter width (grid size)
        self.delta = (mesh.dx * mesh.dy * mesh.dz)**(1/3)
        
        # SGS viscosity
        self.mu_sgs = np.zeros((mesh.nx, mesh.ny, mesh.nz))
    
    def compute_turbulent_viscosity(self, u, v, w):
        """
        Compute subgrid-scale viscosity
        νsgs = (Cs * Δ)^2 * |S|
        """
        # Strain rate magnitude
        S_mag = self.compute_strain_rate_magnitude(u, v, w)
        
        # Smagorinsky model
        self.mu_sgs = self.config.rho * (self.Cs * self.delta)**2 * S_mag
        
        return self.mu_sgs
    
    def compute_strain_rate_magnitude(self, u, v, w):
        """Compute magnitude of strain rate tensor"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        # Velocity gradients
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        dudz = (np.roll(u, -1, axis=2) - np.roll(u, 1, axis=2)) / (2*dz)
        
        dvdx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        dvdz = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2*dz)
        
        dwdx = (np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0)) / (2*dx)
        dwdy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) / (2*dy)
        dwdz = (np.roll(w, -1, axis=2) - np.roll(w, 1, axis=2)) / (2*dz)
        
        # |S| = sqrt(2 * Sij * Sij)
        S_squared = (2*dudx**2 + 2*dvdy**2 + 2*dwdz**2 + 
                     (dudy + dvdx)**2 + (dudz + dwdx)**2 + (dvdz + dwdy)**2)
        
        S_mag = np.sqrt(S_squared)
        
        return S_mag


def create_turbulence_model(config, mesh):
    """Factory function to create turbulence model"""
    if config.turbulence_model == 'k-epsilon':
        return KEpsilonModel(config, mesh)
    elif config.turbulence_model == 'LES':
        return LESModel(config, mesh)
    else:
        raise ValueError(f"Unknown turbulence model: {config.turbulence_model}")
