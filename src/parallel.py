"""
MPI parallelization for distributed computing
Domain decomposition in x-direction
"""

import numpy as np

try:
    from mpi4py import MPI
    MPI_AVAILABLE = True
except ImportError:
    MPI_AVAILABLE = False
    print("Warning: mpi4py not available, running in serial mode")


class MPIDecomposition:
    """
    Handles domain decomposition for parallel computing
    Simple 1D decomposition along x-axis
    """
    
    def __init__(self, mesh, use_mpi=True):
        self.mesh = mesh
        self.use_mpi = use_mpi and MPI_AVAILABLE
        
        if self.use_mpi:
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
        else:
            self.comm = None
            self.rank = 0
            self.size = 1
        
        # Domain decomposition
        self.decompose_domain()
    
    def decompose_domain(self):
        """Decompose domain in x-direction"""
        nx_total = self.mesh.nx
        
        # Divide cells among processes
        cells_per_proc = nx_total // self.size
        remainder = nx_total % self.size
        
        # Calculate local domain size for this rank
        if self.rank < remainder:
            self.nx_local = cells_per_proc + 1
            self.i_start = self.rank * (cells_per_proc + 1)
        else:
            self.nx_local = cells_per_proc
            self.i_start = remainder * (cells_per_proc + 1) + (self.rank - remainder) * cells_per_proc
        
        self.i_end = self.i_start + self.nx_local
        
        # Include ghost cells for communication
        self.nx_ghost = self.nx_local + 2  # one ghost cell on each side
        
        # Neighbor ranks
        self.left_neighbor = self.rank - 1 if self.rank > 0 else MPI.PROC_NULL if self.use_mpi else None
        self.right_neighbor = self.rank + 1 if self.rank < self.size - 1 else MPI.PROC_NULL if self.use_mpi else None
    
    def create_local_array(self, ny, nz):
        """Create array for local domain with ghost cells"""
        return np.zeros((self.nx_ghost, ny, nz))
    
    def exchange_ghost_cells(self, field):
        """
        Exchange ghost cells with neighboring processes
        field shape: (nx_ghost, ny, nz)
        """
        if not self.use_mpi or self.size == 1:
            return field
        
        ny, nz = field.shape[1], field.shape[2]
        
        # Send to right, receive from left
        if self.right_neighbor != MPI.PROC_NULL:
            send_buf = field[-2, :, :].copy()
            self.comm.Send(send_buf, dest=self.right_neighbor, tag=0)
        
        if self.left_neighbor != MPI.PROC_NULL:
            recv_buf = np.empty((ny, nz))
            self.comm.Recv(recv_buf, source=self.left_neighbor, tag=0)
            field[0, :, :] = recv_buf
        
        # Send to left, receive from right
        if self.left_neighbor != MPI.PROC_NULL:
            send_buf = field[1, :, :].copy()
            self.comm.Send(send_buf, dest=self.left_neighbor, tag=1)
        
        if self.right_neighbor != MPI.PROC_NULL:
            recv_buf = np.empty((ny, nz))
            self.comm.Recv(recv_buf, source=self.right_neighbor, tag=1)
            field[-1, :, :] = recv_buf
        
        return field
    
    def gather_field(self, local_field):
        """Gather local fields from all processes to root"""
        if not self.use_mpi or self.size == 1:
            return local_field[1:-1, :, :]  # remove ghost cells
        
        # Remove ghost cells
        interior = local_field[1:-1, :, :]
        
        # Gather sizes
        local_size = interior.shape
        sizes = self.comm.gather(local_size, root=0)
        
        if self.rank == 0:
            # Allocate global array
            ny, nz = local_size[1], local_size[2]
            nx_total = sum(s[0] for s in sizes)
            global_field = np.empty((nx_total, ny, nz))
            
            # Collect from all ranks
            offset = 0
            for r in range(self.size):
                if r == 0:
                    global_field[offset:offset+sizes[r][0], :, :] = interior
                else:
                    recv_buf = np.empty(sizes[r])
                    self.comm.Recv(recv_buf, source=r, tag=2)
                    global_field[offset:offset+sizes[r][0], :, :] = recv_buf
                offset += sizes[r][0]
            
            return global_field
        else:
            self.comm.Send(interior, dest=0, tag=2)
            return None
    
    def scatter_field(self, global_field):
        """Scatter global field from root to all processes"""
        if not self.use_mpi or self.size == 1:
            # Add ghost cells
            ny, nz = global_field.shape[1], global_field.shape[2]
            local = np.zeros((global_field.shape[0] + 2, ny, nz))
            local[1:-1, :, :] = global_field
            return local
        
        if self.rank == 0:
            # Send to each rank
            offset = 0
            for r in range(self.size):
                # Calculate size for rank r
                cells_per_proc = self.mesh.nx // self.size
                remainder = self.mesh.nx % self.size
                
                if r < remainder:
                    nx_r = cells_per_proc + 1
                else:
                    nx_r = cells_per_proc
                
                chunk = global_field[offset:offset+nx_r, :, :]
                
                if r == 0:
                    local = np.zeros((nx_r + 2, chunk.shape[1], chunk.shape[2]))
                    local[1:-1, :, :] = chunk
                else:
                    self.comm.Send(chunk, dest=r, tag=3)
                
                offset += nx_r
        else:
            # Receive
            shape = (self.nx_local, self.mesh.ny, self.mesh.nz)
            recv_buf = np.empty(shape)
            self.comm.Recv(recv_buf, source=0, tag=3)
            
            local = np.zeros((self.nx_ghost, shape[1], shape[2]))
            local[1:-1, :, :] = recv_buf
        
        return local if self.rank != 0 else local
    
    def reduce_max(self, local_value):
        """Find global maximum across all processes"""
        if not self.use_mpi or self.size == 1:
            return local_value
        
        global_max = self.comm.allreduce(local_value, op=MPI.MAX)
        return global_max
    
    def barrier(self):
        """Synchronize all processes"""
        if self.use_mpi and self.size > 1:
            self.comm.Barrier()
    
    def is_root(self):
        """Check if this is the root process"""
        return self.rank == 0


def parallel_print(mpi_decomp, message):
    """Print from root process only"""
    if mpi_decomp.is_root():
        print(message)
