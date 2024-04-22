"""
Visualization module
VTK output for Paraview and basic matplotlib plots
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def write_vtk_structured(filename, mesh, u, v, w, p, T, **kwargs):
    """
    Write structured grid VTK file for visualization in Paraview
    """
    nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
    
    with open(filename, 'w') as f:
        # Header
        f.write("# vtk DataFile Version 3.0\n")
        f.write("CFD Simulation Results\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        
        # Grid dimensions
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        f.write(f"ORIGIN 0.0 0.0 0.0\n")
        f.write(f"SPACING {mesh.dx} {mesh.dy} {mesh.dz}\n")
        
        # Point data
        f.write(f"POINT_DATA {nx*ny*nz}\n")
        
        # Velocity vector
        f.write("VECTORS velocity float\n")
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f"{u[i,j,k]} {v[i,j,k]} {w[i,j,k]}\n")
        
        # Pressure scalar
        f.write("SCALARS pressure float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f"{p[i,j,k]}\n")
        
        # Temperature scalar
        f.write("SCALARS temperature float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f"{T[i,j,k]}\n")
        
        # Velocity magnitude
        vel_mag = np.sqrt(u**2 + v**2 + w**2)
        f.write("SCALARS velocity_magnitude float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f"{vel_mag[i,j,k]}\n")
        
        # Additional fields
        for name, field in kwargs.items():
            f.write(f"SCALARS {name} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        f.write(f"{field[i,j,k]}\n")


def plot_slice(mesh, field, slice_axis='z', slice_pos=0.5, title='Field', save_path=None):
    """
    Plot a 2D slice of a 3D field
    """
    nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
    
    if slice_axis == 'z':
        k = int(slice_pos * nz)
        data = field[:, :, k]
        extent = [0, mesh.Lx, 0, mesh.Ly]
        xlabel, ylabel = 'x', 'y'
    elif slice_axis == 'y':
        j = int(slice_pos * ny)
        data = field[:, j, :]
        extent = [0, mesh.Lx, 0, mesh.Lz]
        xlabel, ylabel = 'x', 'z'
    elif slice_axis == 'x':
        i = int(slice_pos * nx)
        data = field[i, :, :]
        extent = [0, mesh.Ly, 0, mesh.Lz]
        xlabel, ylabel = 'y', 'z'
    
    plt.figure(figsize=(10, 8))
    plt.imshow(data.T, origin='lower', extent=extent, aspect='auto', cmap='jet')
    plt.colorbar(label=title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f'{title} - {slice_axis} slice at {slice_pos}')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_convergence(residuals, save_path=None):
    """Plot convergence history"""
    plt.figure(figsize=(10, 6))
    plt.semilogy(residuals, 'b-', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Residual')
    plt.title('Convergence History')
    plt.grid(True, which='both', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_velocity_vectors(mesh, u, v, w, slice_axis='z', slice_pos=0.5, save_path=None):
    """
    Plot velocity vectors on a 2D slice
    """
    nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
    
    if slice_axis == 'z':
        k = int(slice_pos * nz)
        U = u[:, :, k]
        V = v[:, :, k]
        X, Y = np.meshgrid(mesh.xc, mesh.yc, indexing='ij')
        xlabel, ylabel = 'x', 'y'
    elif slice_axis == 'y':
        j = int(slice_pos * ny)
        U = u[:, j, :]
        V = w[:, j, :]
        X, Y = np.meshgrid(mesh.xc, mesh.zc, indexing='ij')
        xlabel, ylabel = 'x', 'z'
    
    # Downsample for visibility
    skip = max(1, nx // 20)
    
    plt.figure(figsize=(12, 8))
    magnitude = np.sqrt(U**2 + V**2)
    plt.contourf(X, Y, magnitude, levels=20, cmap='jet')
    plt.colorbar(label='Velocity Magnitude')
    plt.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
               U[::skip, ::skip], V[::skip, ::skip],
               color='white', alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f'Velocity Field - {slice_axis} slice')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


class Visualizer:
    """Helper class for visualization"""
    
    def __init__(self, output_dir='results'):
        self.output_dir = output_dir
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    def save_vtk(self, mesh, solver, heat_solver, iteration):
        """Save VTK file for current timestep"""
        filename = f"{self.output_dir}/solution_{iteration:05d}.vtk"
        
        kwargs = {}
        if hasattr(solver.turbulence, 'k'):
            kwargs['k'] = solver.turbulence.k
            kwargs['epsilon'] = solver.turbulence.epsilon
        
        write_vtk_structured(
            filename, mesh,
            solver.u, solver.v, solver.w,
            solver.p, heat_solver.T,
            **kwargs
        )
    
    def save_plots(self, mesh, solver, heat_solver, iteration):
        """Save various plots"""
        # Velocity magnitude
        vel_mag = solver.get_velocity_magnitude()
        plot_slice(mesh, vel_mag, 'z', 0.3, 'Velocity Magnitude',
                   f"{self.output_dir}/vel_mag_{iteration:05d}.png")
        
        # Temperature
        plot_slice(mesh, heat_solver.T, 'z', 0.3, 'Temperature',
                   f"{self.output_dir}/temperature_{iteration:05d}.png")
        
        # Pressure
        plot_slice(mesh, solver.p, 'z', 0.3, 'Pressure',
                   f"{self.output_dir}/pressure_{iteration:05d}.png")
