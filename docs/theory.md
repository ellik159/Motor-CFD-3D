# CFD Theory Notes

Quick reference for the theory behind this implementation.

## Navier-Stokes Equations

Incompressible flow:

```
∇·u = 0                                    (continuity)
∂u/∂t + (u·∇)u = -∇p/ρ + ν∇²u              (momentum)
```

Where:
- u = velocity vector (u, v, w)
- p = pressure
- ρ = density
- ν = kinematic viscosity

## SIMPLE Algorithm

Semi-Implicit Method for Pressure-Linked Equations (Patankar):

1. Guess pressure field p*
2. Solve momentum equations → get u*, v*, w*
3. Solve pressure correction equation: ∇²p' = (ρ/Δt)∇·u*
4. Correct pressure: p = p* + αp·p'
5. Correct velocity: u = u* - (Δt/ρ)∇p'
6. Repeat until convergence

Typical under-relaxation factors:
- αp = 0.3 (pressure)
- αu = 0.7 (velocity)

## k-epsilon Turbulence Model

Standard two-equation RANS model:

```
∂k/∂t + u·∇k = ∇·[(ν + νt/σk)∇k] + Pk - ε
∂ε/∂t + u·∇ε = ∇·[(ν + νt/σε)∇ε] + C1(ε/k)Pk - C2(ε²/k)
```

Turbulent viscosity:
```
νt = Cμ·k²/ε
```

Model constants (standard values):
- Cμ = 0.09
- C1 = 1.44
- C2 = 1.92
- σk = 1.0
- σε = 1.3

Production term:
```
Pk = νt·|S|²
```

where S is the strain rate tensor.

## Large Eddy Simulation (LES)

Smagorinsky subgrid-scale model:

```
νsgs = (Cs·Δ)²·|S|
```

Where:
- Cs ≈ 0.17 (Smagorinsky constant)
- Δ = filter width (grid size)
- |S| = strain rate magnitude

LES directly resolves large eddies and models only small-scale turbulence.

## Energy Equation

Temperature transport:

```
ρCp(∂T/∂t + u·∇T) = ∇·(k∇T) + Q
```

Where:
- Cp = specific heat
- k = thermal conductivity
- Q = heat source

For conjugate heat transfer, need to match:
- Temperature: Tf = Ts at interface
- Heat flux: kf·∇Tf = ks·∇Ts at interface

## Discretization

Central difference (2nd order):
```
∂φ/∂x ≈ (φi+1 - φi-1)/(2Δx)
∂²φ/∂x² ≈ (φi+1 - 2φi + φi-1)/Δx²
```

Upwind (1st order, stable for convection):
```
∂φ/∂x ≈ (φi - φi-1)/Δx  if u > 0
       ≈ (φi+1 - φi)/Δx  if u < 0
```

## Boundary Conditions

Types:
- **Dirichlet**: specify value (e.g., u = 0 at wall)
- **Neumann**: specify gradient (e.g., ∂u/∂n = 0 at outlet)
- **Wall function**: bridge between wall and first cell

For turbulence at walls, typically use:
- k = 0 or small value
- ε from wall function: ε = Cμ³/⁴·k³/²/(κy)

where κ ≈ 0.41 (von Karman constant), y = wall distance

## Dimensionless Numbers

Reynolds number:
```
Re = UL/ν
```
- Re < 2300: laminar
- Re > 4000: turbulent

Prandtl number (heat transfer):
```
Pr = ν/α = μCp/k
```
For air: Pr ≈ 0.7

Nusselt number:
```
Nu = hL/k
```
Measures convective heat transfer efficiency.

## References

- Ferziger & Peric - Computational Methods for Fluid Dynamics
- Patankar - Numerical Heat Transfer and Fluid Flow
- Pope - Turbulent Flows
- Versteeg & Malalasekera - Introduction to CFD

## Notes on Implementation

This implementation uses:
- Collocated grid (not staggered) - simpler but can have checkerboard pressure
- Explicit time stepping - easier to implement but limited by CFL condition
- Simple Jacobi iteration for Poisson equation - slow but works for small grids
- Upwind convection scheme - stable but diffusive

For production CFD:
- Use staggered grid or Rhie-Chow interpolation
- Implicit time stepping
- Multigrid or conjugate gradient for pressure
- Higher-order convection schemes (QUICK, TVD)
- Proper wall functions
- Adaptive time stepping
