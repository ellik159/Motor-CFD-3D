"""
Main Navier-Stokes solver
TODO: refactor this, it's getting messy
Implements SIMPLE algorithm (pressure-velocity coupling)
Based on Patankar's book and stackoverflow answers
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, bicgstab
import time

# debug
DEBUG_SOLVER = False


class NavierStokesSolver:
    """
    3D incompressible Navier-Stokes solver
    Uses SIMPLE (Semi-Implicit Method for Pressure-Linked Equations)
    """
    
    def __init__(self, config, mesh, turbulence_model, bc):
        self.config = config
        self.mesh = mesh
        self.turbulence = turbulence_model
        self.bc = bc
        
        nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
        
        # Velocity fields (staggered grid would be better but using collocated for simplicity)
        self.u = np.zeros((nx, ny, nz))
        self.v = np.zeros((nx, ny, nz))
        self.w = np.zeros((nx, ny, nz))
        
        # Pressure field
        self.p = np.zeros((nx, ny, nz))
        
        # Pressure correction
        self.p_prime = np.zeros((nx, ny, nz))
        
        # Velocity corrections
        self.u_star = np.zeros((nx, ny, nz))
        self.v_star = np.zeros((nx, ny, nz))
        self.w_star = np.zeros((nx, ny, nz))
        
        # Residuals
        self.residuals = []
        
    def solve_timestep(self, dt, iteration=0):
        """
        Solve one timestep using SIMPLE algorithm
        Returns convergence info
        """
        # Step 1: Solve momentum equations with guessed pressure
        self._solve_momentum_x(dt)
        self._solve_momentum_y(dt)
        self._solve_momentum_z(dt)
        
        # Step 2: Solve pressure correction equation
        self._solve_pressure_correction(dt)
        
        # Step 3: Correct velocity and pressure
        self._correct_velocity_pressure()
        
        # Step 4: Update turbulence
        if hasattr(self.turbulence, 'solve_k_equation'):
            # k-epsilon model
            self.turbulence.solve_k_equation(self.u, self.v, self.w, dt)
            self.turbulence.solve_epsilon_equation(self.u, self.v, self.w, dt)
            mu_t = self.turbulence.compute_turbulent_viscosity(self.u, self.v, self.w)
        else:
            # LES model
            mu_t = self.turbulence.compute_turbulent_viscosity(self.u, self.v, self.w)
        
        # Step 5: Apply boundary conditions
        self.u, self.v, self.w = self.bc.apply_velocity_bc(self.u, self.v, self.w)
        self.p = self.bc.apply_pressure_bc(self.p)
        
        # Compute residual
        residual = self._compute_continuity_residual()
        self.residuals.append(residual)
        
        return residual
    
    def _solve_momentum_x(self, dt):
        """Solve momentum equation for u velocity"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        rho = self.config.rho
        mu = self.config.mu
        
        # Get effective viscosity (laminar + turbulent)
        mu_eff = mu + self.turbulence.mu_t if hasattr(self.turbulence, 'mu_t') else mu
        
        # Convection term (using upwind for stability)
        conv = self._compute_convection_term(self.u, self.u, self.v, self.w)
        
        # Diffusion term
        diff = self._compute_diffusion_term(self.u, mu_eff)
        
        # Pressure gradient
        dpdx = -(np.roll(self.p, -1, axis=0) - np.roll(self.p, 1, axis=0)) / (2*dx)
        
        # Time integration (explicit)
        self.u_star = self.u + dt * (-conv + diff + dpdx / rho)
        
        # Under-relaxation
        alpha = self.config.alpha_u
        self.u = alpha * self.u_star + (1 - alpha) * self.u
    
    def _solve_momentum_y(self, dt):
        """Solve momentum equation for v velocity"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        rho = self.config.rho
        mu = self.config.mu
        
        mu_eff = mu + self.turbulence.mu_t if hasattr(self.turbulence, 'mu_t') else mu
        
        conv = self._compute_convection_term(self.v, self.u, self.v, self.w)
        diff = self._compute_diffusion_term(self.v, mu_eff)
        
        dpdy = -(np.roll(self.p, -1, axis=1) - np.roll(self.p, 1, axis=1)) / (2*dy)
        
        self.v_star = self.v + dt * (-conv + diff + dpdy / rho)
        
        alpha = self.config.alpha_u
        self.v = alpha * self.v_star + (1 - alpha) * self.v
    
    def _solve_momentum_z(self, dt):
        """Solve momentum equation for w velocity"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        rho = self.config.rho
        mu = self.config.mu
        
        mu_eff = mu + self.turbulence.mu_t if hasattr(self.turbulence, 'mu_t') else mu
        
        conv = self._compute_convection_term(self.w, self.u, self.v, self.w)
        diff = self._compute_diffusion_term(self.w, mu_eff)
        
        dpdz = -(np.roll(self.p, -1, axis=2) - np.roll(self.p, 1, axis=2)) / (2*dz)
        
        self.w_star = self.w + dt * (-conv + diff + dpdz / rho)
        
        alpha = self.config.alpha_u
        self.w = alpha * self.w_star + (1 - alpha) * self.w
    
    def _solve_pressure_correction(self, dt):
        """
        Solve pressure correction equation
        ∇²p' = (ρ/dt) ∇·u*
        """
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        rho = self.config.rho
        
        # Continuity residual (source term)
        divU = (
            (np.roll(self.u, -1, axis=0) - np.roll(self.u, 1, axis=0)) / (2*dx) +
            (np.roll(self.v, -1, axis=1) - np.roll(self.v, 1, axis=1)) / (2*dy) +
            (np.roll(self.w, -1, axis=2) - np.roll(self.w, 1, axis=2)) / (2*dz)
        )
        
        # Solve Poisson equation for pressure correction
        # Using simple Jacobi iteration (not efficient but works)
        p_prime = np.zeros_like(self.p)
        
        for iter in range(50):  # fixed iterations
            p_prime_old = p_prime.copy()
            
            # Laplacian stencil
            p_prime[1:-1, 1:-1, 1:-1] = (
                (p_prime_old[2:, 1:-1, 1:-1] + p_prime_old[:-2, 1:-1, 1:-1]) / dx**2 +
                (p_prime_old[1:-1, 2:, 1:-1] + p_prime_old[1:-1, :-2, 1:-1]) / dy**2 +
                (p_prime_old[1:-1, 1:-1, 2:] + p_prime_old[1:-1, 1:-1, :-2]) / dz**2 -
                rho / dt * divU[1:-1, 1:-1, 1:-1]
            ) / (2/dx**2 + 2/dy**2 + 2/dz**2)
            
            # BC for pressure correction (zero gradient)
            p_prime[0, :, :] = p_prime[1, :, :]
            p_prime[-1, :, :] = p_prime[-2, :, :]
            p_prime[:, 0, :] = p_prime[:, 1, :]
            p_prime[:, -1, :] = p_prime[:, -2, :]
            p_prime[:, :, 0] = p_prime[:, :, 1]
            p_prime[:, :, -1] = p_prime[:, :, -2]
        
        self.p_prime = p_prime
    
    def _correct_velocity_pressure(self):
        """Correct velocity and pressure fields"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        rho = self.config.rho
        dt = self.config.dt
        
        # Velocity correction
        dp_dx = (np.roll(self.p_prime, -1, axis=0) - np.roll(self.p_prime, 1, axis=0)) / (2*dx)
        dp_dy = (np.roll(self.p_prime, -1, axis=1) - np.roll(self.p_prime, 1, axis=1)) / (2*dy)
        dp_dz = (np.roll(self.p_prime, -1, axis=2) - np.roll(self.p_prime, 1, axis=2)) / (2*dz)
        
        self.u -= dt / rho * dp_dx
        self.v -= dt / rho * dp_dy
        self.w -= dt / rho * dp_dz
        
        # Pressure correction with under-relaxation
        alpha_p = self.config.alpha_p
        self.p += alpha_p * self.p_prime
    
    def _compute_convection_term(self, phi, u, v, w):
        """Compute convective term u·∇phi using upwind scheme"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        # Upwind scheme
        dphi_dx_f = (np.roll(phi, -1, axis=0) - phi) / dx
        dphi_dx_b = (phi - np.roll(phi, 1, axis=0)) / dx
        conv_x = np.where(u > 0, u * dphi_dx_b, u * dphi_dx_f)
        
        dphi_dy_f = (np.roll(phi, -1, axis=1) - phi) / dy
        dphi_dy_b = (phi - np.roll(phi, 1, axis=1)) / dy
        conv_y = np.where(v > 0, v * dphi_dy_b, v * dphi_dy_f)
        
        dphi_dz_f = (np.roll(phi, -1, axis=2) - phi) / dz
        dphi_dz_b = (phi - np.roll(phi, 1, axis=2)) / dz
        conv_z = np.where(w > 0, w * dphi_dz_b, w * dphi_dz_f)
        
        return conv_x + conv_y + conv_z
    
    def _compute_diffusion_term(self, phi, mu):
        """Compute diffusion term ν∇²phi"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        rho = self.config.rho
        nu = mu / rho
        
        # Laplacian
        d2phi = (
            (np.roll(phi, 1, axis=0) - 2*phi + np.roll(phi, -1, axis=0)) / dx**2 +
            (np.roll(phi, 1, axis=1) - 2*phi + np.roll(phi, -1, axis=1)) / dy**2 +
            (np.roll(phi, 1, axis=2) - 2*phi + np.roll(phi, -1, axis=2)) / dz**2
        )
        
        return nu * d2phi
    
    def _compute_continuity_residual(self):
        """Compute continuity equation residual (mass conservation)"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        divU = (
            (np.roll(self.u, -1, axis=0) - np.roll(self.u, 1, axis=0)) / (2*dx) +
            (np.roll(self.v, -1, axis=1) - np.roll(self.v, 1, axis=1)) / (2*dy) +
            (np.roll(self.w, -1, axis=2) - np.roll(self.w, 1, axis=2)) / (2*dz)
        )
        
        residual = np.max(np.abs(divU))
        return residual
    
    def get_velocity_magnitude(self):
        """Compute velocity magnitude"""
        return np.sqrt(self.u**2 + self.v**2 + self.w**2)
    
    def get_vorticity(self):
        """Compute vorticity magnitude"""
        dx = self.mesh.dx
        dy = self.mesh.dy
        dz = self.mesh.dz
        
        # ω = ∇ × u
        dwdy = (np.roll(self.w, -1, axis=1) - np.roll(self.w, 1, axis=1)) / (2*dy)
        dvdz = (np.roll(self.v, -1, axis=2) - np.roll(self.v, 1, axis=2)) / (2*dz)
        omega_x = dwdy - dvdz
        
        dudz = (np.roll(self.u, -1, axis=2) - np.roll(self.u, 1, axis=2)) / (2*dz)
        dwdx = (np.roll(self.w, -1, axis=0) - np.roll(self.w, 1, axis=0)) / (2*dx)
        omega_y = dudz - dwdx
        
        dvdx = (np.roll(self.v, -1, axis=0) - np.roll(self.v, 1, axis=0)) / (2*dx)
        dudy = (np.roll(self.u, -1, axis=1) - np.roll(self.u, 1, axis=1)) / (2*dy)
        omega_z = dvdx - dudy
        
        vorticity = np.sqrt(omega_x**2 + omega_y**2 + omega_z**2)
        return vorticity
