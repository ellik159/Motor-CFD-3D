"""
Mesh handling for CFD simulations
Simple structured cartesian grid for now
TODO: add unstructured mesh support
"""

import numpy as np


class CartesianMesh:
    """3D Cartesian structured mesh"""
    
    def __init__(self, nx, ny, nz, Lx, Ly, Lz):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        
        self.dx = Lx / nx
        self.dy = Ly / ny
        self.dz = Lz / nz
        
        # Cell volumes
        self.dV = self.dx * self.dy * self.dz
        
        # Generate coordinate arrays
        self.x = np.linspace(0, Lx, nx+1)
        self.y = np.linspace(0, Ly, ny+1)
        self.z = np.linspace(0, Lz, nz+1)
        
        # Cell centers
        self.xc = 0.5 * (self.x[:-1] + self.x[1:])
        self.yc = 0.5 * (self.y[:-1] + self.y[1:])
        self.zc = 0.5 * (self.z[:-1] + self.z[1:])
        
        # Create 3D grid
        self.X, self.Y, self.Z = np.meshgrid(self.xc, self.yc, self.zc, indexing='ij')
        
    def get_cell_centers(self):
        """Return cell center coordinates"""
        return self.X, self.Y, self.Z
    
    def get_cell_volume(self):
        """Return cell volume"""
        return self.dV
    
    def get_face_areas(self):
        """Return face areas for x, y, z faces"""
        Ax = self.dy * self.dz
        Ay = self.dx * self.dz
        Az = self.dx * self.dy
        return Ax, Ay, Az
    
    def get_total_cells(self):
        """Total number of cells"""
        return self.nx * self.ny * self.nz
    
    def create_motor_geometry(self, motor_radius=0.15, motor_height=0.3):
        """
        Create a simple motor geometry (cylinder)
        Returns solid mask (1 = solid, 0 = fluid)
        """
        # Center motor in domain
        cx = self.Lx / 2
        cy = self.Ly / 2
        
        # Create cylindrical mask
        solid = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        
        for i in range(self.nx):
            for j in range(self.ny):
                for k in range(self.nz):
                    x = self.xc[i]
                    y = self.yc[j]
                    z = self.zc[k]
                    
                    # Check if inside cylinder
                    r = np.sqrt((x - cx)**2 + (y - cy)**2)
                    if r < motor_radius and z < motor_height:
                        solid[i, j, k] = True
        
        return solid


def load_mesh(config):
    """Factory function to create mesh from config"""
    mesh = CartesianMesh(
        config.nx, config.ny, config.nz,
        config.Lx, config.Ly, config.Lz
    )
    return mesh
