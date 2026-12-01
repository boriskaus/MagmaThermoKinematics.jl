<h1> <img src="docs/src/assets/logo.png" alt="MagmaThermoKinematics.jl" width="50"> MagmaThermoKinematics.jl </h1>

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://boriskaus.github.io/MagmaThermoKinematics.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/)
[![Build Status](https://github.com/boriskaus/MagmaThermoKinematics.jl/workflows/CI/badge.svg)](https://github.com/boriskaus/MagmaThermoKinematics.jl/actions)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18412203.svg)](https://zenodo.org/doi/10.5281/zenodo.18412203)
[![codecov](https://codecov.io/gh/boriskaus/MagmaThermoKinematics.jl/graph/badge.svg?token=RHOL3SU2YE)](https://codecov.io/gh/boriskaus/MagmaThermoKinematics.jl)
[![status](https://joss.theoj.org/papers/2439033fcee4e1807e216412d01ab35f/status.svg)](https://joss.theoj.org/papers/2439033fcee4e1807e216412d01ab35f)

Understanding how magmatic systems work is of interest to a wide range of Earth Scientists.

This easy to use and versatile package simulates the thermal evolution of magmatic systems following the intrusion of dikes and sills. It can take 2D, 2D axisymmetric and 3D geometries into account, and works on both parallel CPU's and GPU's. A finite difference discretization is employed for the energy equation (with explicit or implicit time stepping, on uniform or refined grids), combined with semi-Lagrangian advection and tracers to track the thermal evolution of emplaced magma. Dikes are emplaced kinematically and the host rock is shifted to accommodate space for the intruding dikes/sills, in a number of ways including by using analytical models for penny-shaped cracks in elastic media. Cooling, crystallizing and latent heat effects are taken into account, and the thermal evolution of tracers can be used to simulate zircon age distributions.

Beyond the thermal evolution, the package can follow the magma chamber that forms from the intrusions: its overpressure builds up from the injected magma and relaxes viscously into the warm host rock, and it erupts once the overpressure is high enough for a dike to reach the surface. The erupted volume is removed from the chamber, the host rock and the free surface move accordingly, and the resulting volumes, timing and surface deformation can be compared with observations. Convection in melt-rich regions is parameterised through an effective conductivity, heat loss out of the plane can be included in 2D sections, and the model setup (topography, geological units, initial temperature) can be built from geophysical and geological data with GeophysicalModelGenerator.jl.

Below we give a number of example scripts that show how it can be used to simulate a number of scenarios.

## Features
- **2D, 2D axisymmetric and 3D**, on multithreaded CPUs and on GPUs ([KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)), in single or double precision.
- **Explicit or implicit time stepping**: the [implicit enthalpy solver](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/man/implicit_solver) conserves energy, treats latent heat exactly for any time step, and is limited by accuracy rather than stability.
- **Dike and sill emplacement** with [InjectSills.jl](https://github.com/JuliaGeodynamics/InjectSills.jl): penny-shaped sills, elliptical dikes, the Geneva and UCLA modes.
- **Magma-chamber overpressure and [eruptions](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/man/eruptions)**: chamber tracking on the grid; overpressure from the mass balance of a compressible, water-bearing magma; eruption when the overpressure is critical and a dike can reach the surface; host-rock displacement; a moving free surface.
- **Convective cooling of magma bodies**: effective conductivity of convecting magma from a Nusselt–Rayleigh relation.
- **Out-of-plane heat loss** for planar 2D sections, to mimic 3D cases.
- **Tracers and [zircon ages](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/man/zircon_growth)**: the UCLA and Geneva methods (benchmarked in [Schmitt et al., 2023](https://doi.org/10.1130/GES02563.1)), or zircon growth following the approach of Oleg Melnik, with [ZirconGrowth.jl](https://github.com/JuliaGeodynamics/ZirconGrowth.jl).
- **Material properties** from [GeoParams.jl](https://github.com/JuliaGeodynamics/GeoParams.jl), including melt fractions from precomputed [MAGEMin](https://github.com/ComputationalThermodynamics/MAGEMin) phase diagrams (with the implicit solver; see [melting parameterisations](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/man/MeltingParameterisations)).
- **Integration with [GeophysicalModelGenerator.jl](https://github.com/JuliaGeodynamics/GeophysicalModelGenerator.jl)** (GMG), to take existing geophysical and geological data into account: the setup (topography, geological units, initial thermal structure) is built in GMG, where it can be compared with tomography, seismicity, published cross-sections and other data, and then run with `MTK_GeoParams` and user callbacks. A sticky-air boundary condition holds the topography at the surface temperature. See the [MTK_GMG examples](https://boriskaus.github.io/MagmaThermoKinematics.jl/dev/man/example_mtk_gmg).

## Contents
- [MagmaThermoKinematics.jl](#magmathermokinematicsjl)
  - [Features](#features)
  - [Contents](#contents)
  - [100-lines 2D example](#100-lines-2d-example)
  - [100-lines 3D example](#100-lines-3d-example)
  - [Dependencies](#dependencies)
  - [Installation](#installation)
  - [Ongoing development](#ongoing-development)
  - [Related work](#related-work)
  - [Benchmarks](#benchmarking)
  - [Citing](#citing-magmathermokinematics.jl)

## 100-lines 2D example
A simple example that simulates the emplacement of dikes within the crust over a period of 10'000 years is shown below.

![2-D dike intrusion](examples/movies/Example2D.gif)

The code to simulate this, including visualization, is <100 lines (if we remove empty ones) and the key parts of it are shown below
```julia
using MagmaThermoKinematics
# using CUDA                        # for an NVIDIA GPU, then: backend = CUDABackend()
backend = CPU()
using InjectSills
using CairoMakie

#------------------------------------------------------------------------------------------
@views function MainCode_2D();
Nx,Nz                   =   500,500
Grid                    =   CreateGrid(size=(Nx,Nz), extent=(30e3, 30e3)) # grid points & domain size
Num                     =   Numeric_params(verbose=false)                   # Nonlinear solver options

# Set material parameters
MatParam                =   (
        SetMaterialParams(Name="Rock", Phase=1,
             Density    = ConstantDensity(ρ=2800kg/m^3),
           HeatCapacity = ConstantHeatCapacity(Cp=1050J/kg/K),
           Conductivity = ConstantConductivity(k=1.5Watt/K/m),
             LatentHeat = ConstantLatentHeat(Q_L=350e3J/kg),
                Melting = MeltingParam_Caricchi()),
                            )

GeoT                    =   20.0/1e3;                   # Geothermal gradient [K/km]
W_in, H_in              =   5e3,    0.2e3;              # Width and thickness of dike
T_in                    =   900;                        # Intrusion temperature
InjectionInterval       =   0.1kyr;                     # Inject a new dike every X kyrs
maxTime                 =   25kyr;                      # Maximum simulation time in kyrs
H_ran, W_ran            =   Grid.L.*[0.3; 0.4];         # Size of domain in which we randomly place dikes and range of angles
κ                       =   1.2/(2800*1050);            # thermal diffusivity
dt                      =   minimum(Grid.Δ.^2)/κ/10;    # stable timestep (required for explicit FD)
nt                      =   floor(Int64,maxTime/dt);    # number of required timesteps
nTr_dike                =   300;                        # number of tracers inserted per dike

# Array initializations
Arrays = CreateArrays(Dict( (Nx,  Nz)=>(T=0,T_K=0, T_it_old=0, Tupdate=0, Rho=2800, Cp=1050, Tnew=0,  Hr=0, Hl=0, Kc=1, P=0, X=0, Z=0, ϕₒ=0, ϕ=0, dϕdT=0)); backend)
# CPU buffers
Tnew_cpu                =   Matrix{Float64}(undef, Grid.N...)
Phi_melt_cpu            =   similar(Tnew_cpu)
Phases                  =   similar(Arrays.T, Int64); fill!(Phases, 1)

GridArray!(Arrays.X, Arrays.Z, Grid)
Tracers                 =   StructArray{Tracer{Float32}}(undef, 1)                   # Initialize tracers
Arrays.T               .=   -Arrays.Z.*GeoT;                                        # Initial (linear) temperature profile

# Preparation of visualization
x, z        =   Grid.coord1D[1]/1e3, Grid.coord1D[2]/1e3
T_plot, ϕ_plot, title = Observable(Array(Arrays.T)), Observable(Array(Arrays.ϕ)), Observable("0.0 kyrs")
fig         =   Figure(size=(1000,450))
ax1         =   Axis(fig[1,1], aspect=DataAspect(), xlabel="Width [km]", ylabel="Depth [km]", title=title)
Colorbar(fig[1,2], heatmap!(ax1, x, z, T_plot, colormap=:lajolla, colorrange=(0.,900.)), label="Temperature")
ax2         =   Axis(fig[1,3], aspect=DataAspect(), xlabel="Width [km]")
Colorbar(fig[1,4], heatmap!(ax2, x, z, ϕ_plot, colormap=:nuuk, colorrange=(0.,1.)), label="Melt Fraction")
anim        =   VideoStream(fig, framerate=15)

time, dike_inj, InjectVol, Time_vec,Melt_Time = 0.0, 0.0, 0.0,zeros(nt,1),zeros(nt,1);
for it = 1:nt   # Time loop

    if floor(time/InjectionInterval)> dike_inj       # Add new dike every X years
        dike_inj  =     floor(time/InjectionInterval)                                               # Keeps track on what was injected already
        cen       =     (Grid.max .+ Grid.min)./2 .+ rand(-0.5:1e-3:0.5, 2).*[W_ran;H_ran];         # Randomly vary center of dike
        if cen[end]<-12e3;
            Angle_rand = rand( 80.0:0.1:100.0)                                      # Orientation: near-vertical @ depth
        else
            Angle_rand = rand(-10.0:0.1:10.0);
        end                                  # Orientation: near-vertical @ shallower depth
        sill      =     EllipticalIntrusion(Center=Point2(cen[1],cen[2])*m, Angle=Vec1(Angle_rand)*NoUnits, W=W_in*m, H=H_in*m)
        Tnew_cpu .=     Array(Arrays.T)
        Tracers, Tnew_cpu, Vol, _, _   =   inject_sills(Tracers, Tnew_cpu, Grid.coord1D, sill, T_in, 2, nTr_dike);   # Add dike, move hostrocks
        copyto!(Arrays.T, Tnew_cpu)
        InjectVol +=    Vol                                                                 # Keep track of injected volume
        println("Added new dike; total injected magma volume = $(round(InjectVol/km³,digits=2)) km³; rate Q=$(round(InjectVol/(time),digits=2)) m³/s")
    end

    Nonlinear_Diffusion_step!(Arrays, MatParam, Phases, Grid, dt, Num)   # Perform a nonlinear diffusion step

    copy_arrays_GPU2CPU!(Tnew_cpu, Phi_melt_cpu, Arrays.Tnew, Arrays.ϕ)     # Copy arrays to CPU to update properties
    UpdateTracers_T_ϕ!(Tracers, Grid.coord1D, Tnew_cpu, Phi_melt_cpu);      # Update info on tracers

    Arrays.T .= Arrays.Tnew                                # Update temperature
    time                =   time + dt;                                      # Keep track of evolved time
    Melt_Time[it]       =   sum(Arrays.ϕ)/prod(Grid.N)                      # Melt fraction in crust
    Time_vec[it]        =   time;                                           # Vector with time
    println(" Timestep $it = $(round(time/kyr*100)/100) kyrs")

    if mod(it,20)==0  # Visualization
        T_plot[]    =   Array(Arrays.T)
        ϕ_plot[]    =   Array(Arrays.ϕ)
        title[]     =   "$(round(time/kyr, digits=2)) kyrs"
        recordframe!(anim)
    end
end
save("Example2D.gif", anim)   # create gif animation
return Time_vec, Melt_Time, Tracers, Grid, Arrays;
end # end of main function

Time_vec, Melt_Time, Tracers, Grid, Arrays = MainCode_2D(); # start the main code
save("Time_vs_Melt_Example2D.png", lines(vec(Time_vec/kyr), vec(Melt_Time), axis=(xlabel="Time [kyrs]", ylabel="Fraction of crust that is molten"))) # Create plot

```
The main routines are thus ``inject_sills(..)``, which inserts a new dike or sill (of given dimensions and orientation) into the domain using the [InjectSills.jl](https://github.com/JuliaGeodynamics/InjectSills.jl) package, and ``Nonlinear_Diffusion_step!(...)``, which computes thermal diffusion. Variable thermal conductivity, and latent heat are all taken into account.

If you have a multicore processor (chances are very high that you do), the code can also take advantage of that. The only thing that you have to do is start julia with multiple threads, which on linux or macOS is done with:
```
$julia --threads=8
```
You can check how many threads you are using by:
```julia
julia> Threads.nthreads()
8
```
You start the simulation with
```julia
julia> include("Example2D.jl")
```
provided that you are in the same directory as the file (check that with `pwd()`).

If you have a machine with a built-in NVIDIA graphics card, you can run the code on it by loading CUDA and selecting the CUDA backend (GPU backends are not tested in CI):
```julia
using CUDA
backend = CUDABackend()
```

The full code example can be downloaded [here](./examples/Example2D.jl)

## 100-lines 3D example
To go from 2D to 3D, only a few minor changes to the code above are required. To make it more realistic, the 3D example uses real topography, which [GeophysicalModelGenerator](https://github.com/JuliaGeodynamics/GeophysicalModelGenerator.jl) (≥ 0.7.23, add it to your environment) downloads without needing GMT; the air above the surface is held at 0°C. A movie of our example is:
![3-D dike intrusion](examples/movies/Example3D.gif)

Here the full 3D code:
```julia
using MagmaThermoKinematics
using CUDA
backend = CUDABackend()                 # runs on an NVIDIA GPU; without one, use backend = CPU() (and drop `using CUDA`)
using InjectSills
using WriteVTK
using GeophysicalModelGenerator                                   # downloads the topography (no GMT needed)

#------------------------------------------------------------------------------------------
@views function MainCode_3D()
    Nx, Ny, Nz = 250, 250, 250
    Grid = CreateGrid(size = (Nx, Ny, Nz), x = (-15.0e3, 15.0e3), y = (-15.0e3, 15.0e3), z = (-30.0e3, 4.0e3)) # grid points & domain [m]
    Num = Numeric_params(verbose = false, sticky_air_BC = true, AirPhase = 0)   # Nonlinear solver options; air (phase 0) is held at 0°C

    # Real topography, interpolated on the x,y grid
    Topo = import_topo(lon = [-71.9, -71.1], lat = [-39.95, -39.35], res = "03s")
    X, Y, Z = xyz_grid(Grid.coord1D[1] / 1.0e3, Grid.coord1D[2] / 1.0e3, 0)
    Surf = project_CartData(CartData(X, Y, Z, (Z = Z,)), Topo, ProjectionPoint(Lat = -39.6375, Lon = -71.5025))

    # Set material parameters
    MatParam = (
        SetMaterialParams(
            Name = "Air", Phase = 0,
            Density = ConstantDensity(ρ = 2800kg / m^3),
            HeatCapacity = ConstantHeatCapacity(Cp = 1050J / kg / K),
            Conductivity = ConstantConductivity(k = 1.5Watt / K / m)
        ),
        SetMaterialParams(
            Name = "Rock", Phase = 1,
            Density = ConstantDensity(ρ = 2800kg / m^3),
            HeatCapacity = ConstantHeatCapacity(Cp = 1050J / kg / K),
            Conductivity = ConstantConductivity(k = 1.5Watt / K / m),
            LatentHeat = ConstantLatentHeat(Q_L = 350.0e3J / kg),
            Melting = MeltingParam_Caricchi()
        ),
    )

    GeoT = 20.0 / 1.0e3                    # Geothermal gradient [K/km]
    W_in, H_in = 5.0e3, 0.5e3               # Width and thickness of dike
    T_in = 900.0                       # Intrusion temperature
    InjectionInterval = 0.1kyr                      # Inject a new dike every X kyrs
    maxTime = 15kyr                       # Maximum simulation time in kyrs
    H_ran, W_ran = Grid.L[1] * 0.3, Grid.L[3] * 0.4 # Size of domain in which we randomly place dikes and range of angles
    κ = 1.2 / (2800 * 1050)             # thermal diffusivity
    dt = minimum(Grid.Δ .^ 2) / κ / 10     # stable timestep (required for explicit FD)
    nt = floor(Int64, maxTime / dt)     # number of required timesteps
    nTr_dike = 300                         # number of tracers inserted per dike

    # Array initializations
    Arrays = CreateArrays(Dict((Nx, Ny, Nz) => (T = 0, T_K = 0, T_it_old = 0, Tupdate = 0, Rho = 2800, Cp = 1050, Tnew = 0, Hr = 0, Hl = 0, Kc = 1, P = 0, X = 0, Y = 0, Z = 0, ϕₒ = 0, ϕ = 0, dϕdT = 0)); backend)
    # CPU buffers
    Tnew_cpu = zeros(Float64, Grid.N...)
    Phi_melt_cpu = similar(Tnew_cpu)

    GridArray!(Arrays.X, Arrays.Y, Arrays.Z, Grid)
    Tracers = StructArray{Tracer{Float32}}(undef, 1)                   # Initialize tracers
    Zsurf = copyto!(similar(Arrays.T, Nx, Ny, 1), Surf.z.val .* 1.0e3)   # surface elevation [m]
    Phases = similar(Arrays.T, Int64); Phases .= ifelse.(Arrays.Z .> Zsurf, 0, 1) # air above the surface, rock below
    Arrays.T .= max.(Zsurf .- Arrays.Z, 0) .* GeoT                        # Initial (linear) temperature profile below the surface

    # Preparation of VTK/Paraview output
    if isdir("viz3D_out") == false
        mkdir("viz3D_out")
    end
    loadpath = "./viz3D_out/"
    pvd = paraview_collection("Example3D")

    time, dike_inj, InjectVol, Time_vec, Melt_Time = 0.0, 0.0, 0.0, zeros(nt, 1), zeros(nt, 1)
    for it in 1:nt   # Time loop

        if floor(time / InjectionInterval) > dike_inj       # Add new dike every X years
            dike_inj = floor(time / InjectionInterval)                                               # Keeps track on what was injected already
            cen = (Grid.max .+ Grid.min) ./ 2 .+ rand(-0.5:1.0e-3:0.5, 3) .* [W_ran;W_ran;H_ran]    # Randomly vary center of dike
            if cen[end] < -12.0e3
                Angle_rand = [rand(80.0:0.1:100.0); rand(0:360)]                        # Dikes at depth
            else
                Angle_rand = [rand(-10.0:0.1:10.0); rand(0:360)]
            end                    # Sills at shallower depth
            sill = InjectSills.EllipticalIntrusion(Center = InjectSills.Point3(cen[1], cen[2], cen[3]) * m, Angle = InjectSills.Vec2(Angle_rand[1], Angle_rand[end]) * NoUnits, W = W_in * m, H = H_in * m)
            Tnew_cpu .= Array(Arrays.T)
            Tracers, Tnew_cpu, Vol, _, _ = inject_sills(Tracers, Tnew_cpu, Grid.coord1D, sill, T_in, 2, nTr_dike)    # Add dike, move hostrocks
            copyto!(Arrays.T, Tnew_cpu)
            InjectVol += Vol                                                                 # Keep track of injected volume
            println("Added new dike; total injected magma volume = $(round(InjectVol / km³, digits = 2)) km³; rate Q=$(round(InjectVol / (time), digits = 2)) m³/s")
        end

        Nonlinear_Diffusion_step!(Arrays, MatParam, Phases, Grid, dt, Num)   # Perform a nonlinear diffusion step

        copy_arrays_GPU2CPU!(Tnew_cpu, Phi_melt_cpu, Arrays.Tnew, Arrays.ϕ)     # Copy arrays to CPU to update properties
        UpdateTracers_T_ϕ!(Tracers, Grid.coord1D, Tnew_cpu, Phi_melt_cpu)       # Update info on tracers

        Arrays.T .= Arrays.Tnew                                # Update temperature
        time = time + dt                                       # Keep track of evolved time
        Melt_Time[it] = sum(Arrays.ϕ) / prod(Grid.N)                      # Melt fraction in crust
        Time_vec[it] = time                                            # Vector with time
        println(" Timestep $it = $(round(time / kyr * 100) / 100) kyrs")

        if mod(it, 4) == 0  # Visualisation
            x, y, z = Grid.coord1D[1], Grid.coord1D[2], Grid.coord1D[3]
            vtkfile = vtk_grid("./viz3D_out/ex3D_$(Int32(it + 1.0e4))", Vector(x / 1.0e3), Vector(y / 1.0e3), Vector(z / 1.0e3)) # 3-D VTK file
            vtkfile["Temperature"] = Array(Arrays.T); vtkfile["MeltFraction"] = Array(Arrays.ϕ); vtkfile["Phases"] = Array(Phases) # Store fields in file
            outfiles = vtk_save(vtkfile); pvd[time / kyr] = vtkfile                                   # Save file & update pvd file
        end
    end
    vtk_save(pvd)
    return Time_vec, Melt_Time, Tracers, Grid, Arrays
end # end of main function

Time_vec, Melt_Time, Tracers, Grid, Arrays = MainCode_3D(); # start the main code
```
The result of the script are a range of VTK files, which can be visualized with the 3D software [Paraview](https://www.paraview.org). The full code example can be downloaded [here](./examples/Example3D.jl), and the ParaView Python script that renders the movie (with `pvbatch`) is available [here](./examples/movies/Example3D_Paraview.py).

## Dependencies
We rely on [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) for the energy solver kernels (which run on CPUs and GPUs), [GeoParams.jl](https://github.com/JuliaGeodynamics/GeoParams.jl) to define material properties (such as nonlinear conductivity, melting, etc.), [InjectSills.jl](https://github.com/JuliaGeodynamics/InjectSills.jl) to kinematically emplace dikes and sills (penny-shaped cracks, elliptical intrusions, cylindrical top-accreting bodies), [StructArrays.jl](https://github.com/JuliaArrays/StructArrays.jl) to generate an array of tracer structures, [Random.jl](https://docs.julialang.org/en/v1/stdlib/Random/) for random number generation, [Parameters.jl](https://github.com/mauro3/Parameters.jl) to simplify setting parameters, [Interpolations.jl](https://github.com/JuliaMath/Interpolations.jl) to interpolate properties such as temperature from a fixed grid to tracers, and [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl) for speed. All these dependencies should be installed automatically if you install `MagmaThermoKinematics.jl`.

[Makie.jl](https://docs.makie.org) (through CairoMakie) is employed for plotting, and [WriteVTK.jl](https://github.com/jipolanco/WriteVTK.jl) is used in the 3D example to generate `*.vtr/*.pvd` files that can be visualized with [Paraview](https://www.paraview.org). You have to add both packages yourself; they are however anyways useful to have.

If you want to apply it to a real-world system, you can use the [GeophysicalModelGenerator](https://github.com/JuliaGeodynamics/GeophysicalModelGenerator.jl) package to create a setup. We have a few examples to demonstrate his package integrates with `MTK`.

## Installation
After installing julia in the usual manner, you can add (and test) the package with
```
julia>]
  pkg> add MagmaThermoKinematics
  pkg> test MagmaThermoKinematics
```
Dependencies such as `KernelAbstractions.jl` are installed automatically.
The testing suite run above performs a large number of tests and, among others, compares the results with analytical solutions for advection/diffusion. Let us know if you encounter problems.

If you want to run the examples and create plots, you may also want to install these packages:
```
julia>]
  pkg> add CairoMakie
  pkg> add WriteVTK
```
Next, you can download one of the codes above, put it in your current directory, and start it with
```
julia> include("Example2D.jl")
```
And finally, if you have installed this package previously on your system, but want to update it to the latest version:
```
julia>]
  pkg> update MagmaThermoKinematics
```

If you are interested in running benchmark scenarios, comparing `MagmaThermoKinematics.jl`, versus codes previously used by the `Geneva` (Gregor Weber, Luca Caricchi) and `UCLA` (Oscar Lovera) research group, run this:
```
julia> include("examples/Example2D_ZASSy.jl")
```

## Ongoing development

We are working on a more general magmatic systems software as part of the [MAGMA](https://magma.uni-mainz.de) project funded by the European Research Council. That will not only include thermal diffusion solvers and kinematically emplaced dikes (as done here), but also mechanical multiphysics solvers (to compute stress and deformation rate in the system, for example). For that we follow a modular and reusable software approach, where various software components are defined in external and re-usable packages, which will ultimately make it easier to write new software and apply that to natural cases. An example is the [GeoParams.jl](https://github.com/JuliaGeodynamics/GeoParams.jl) package where material properties (e.g., density, heat capacity, thermal conductivity) are defined, that can be used by other packages (such as MagmaThermoKinematics.jl). The advantage of this approach is that such material properties only have to be defined once, and can subsequently be used in a whole range of software packages.
If you are interested in this, have a look at [https://github.com/JuliaGeodynamics/](https://github.com/JuliaGeodynamics/).

## Benchmarking
MagmaThermoKinematics was benchmarked versus the code of the UCLA group (Oscar Lovera) and the Geneva Group (Gregor Weber). Very good agreement was found between `MTK` and the other codes as described in

- Schmitt, A.K., Sliwinski, J., Caricchi, L., Bachmann, O., Riel, N., Kaus, B.J.P., de Léon, A.C., Cornet, J., Friedrichs, B., Lovera, O., Sheldrake, T., Weber, G., 2023. Zircon age spectra to quantify magma evolution. Geosphere 19. https://doi.org/10.1130/GES02563.1

Note that quite large differences in the thermal structure can occur, even for the same magma flux, depending on the *assumption* you make on where and how magma is intruded (underplating, central injection, injection through dikes). Often, but not always, this difference is larger than the effect of using different material parameters.

## Related work
Thermal-kinematic codes such as the ones presented here have been around for some time with various degrees of sophistication (e.g., [1],[2],[3],[4],[5]). A recent effort in Julia, similar to what we do here, is described in [6].

Yet, as far as we are aware, the source code of these other packages is currently not openly available (at least not in a non-binary format), which makes it often non-straightforward to understand what is actually done under the hood. No existing code works in 3D and can take advantage of GPU's.

[1] Dufek, J., & Bergantz, G. W. (2005). Lower crustal magma genesis and preservation: A stochastic framework for the evaluation of basalt–crust interaction. *Journal of Petrology*, 46(11), 2167–2195. [https://doi.org/10.1093/petrology/egi049](https://doi.org/10.1093/petrology/egi049)

[2] Annen, C., Blundy, J. D., & Sparks, R. S. J. (2006). The genesis of intermediate and silicic magmas in deep crustal hot zones. *Journal of Petrology*. 47(3), 505–539. [https://doi.org/10.1093/petrology/egi084](https://doi.org/10.1093/petrology/egi084)

[4] Caricchi, L., Annen, C., Blundy, J., Simpson, G., & Pinel, V. (2014). Frequency and magnitude of volcanic eruptions controlled by magma injection and buoyancy. *Nature Geoscience*, 7, 126–130. [https://doi.org/10.1038/NGEO2041](https://doi.org/10.1038/NGEO2041)

[5] Tierney, C. R., Schmitt, A. K., Lovera, O. M., & de Silva, S. L. (2016). Voluminous plutonism during a period of volcanic quiescence revealed by thermochemical modeling of zircon. *Geology*, 44, 683–686. [https://doi.org/10.1130/G37968.1](https://doi.org/10.1130/G37968.1)

[6] Melnik, O.E., Utkin, I.S., Bindeman, I.N., 2021. Magma Chamber Formation by Dike Accretion and Crustal Melting: 2D Thermo‐Compositional Model With Emphasis on Eruptions and Implication for Zircon Records. *J Geophys Res Solid Earth* 126. [https://doi.org/10.1029/2021JB023008](https://doi.org/10.1029/2021JB023008). A preprint of their work is available [here](https://www.essoar.org/doi/10.1002/essoar.10505594.1).


## Citing MagmaThermoKinematics.jl

If you use MagmaThermoKinematics, please cite:

1) The exact version of the software that you used to produce results. We automatically create a permanent [Zenodo](https://zenodo.org/badge/latestdoi/337510164) of every release version of the code (see the right bottom part of the Zenodo page for the correct citation). You can list this citation in the publication list

2) Schmitt, A.K., Sliwinski, J., Caricchi, L., Bachmann, O., Riel, N., Kaus, B.J.P., de Léon, A.C., Cornet, J., Friedrichs, B., Lovera, O., Sheldrake, T., Weber, G., 2023. Zircon age spectra to quantify magma evolution. Geosphere 19. https://doi.org/10.1130/GES02563.1

The Schmitt et al. (2023) paper shows benchmarks of how `MagmaThermoKinematics` compares to other software packages. The appendix of this paper also clarifies the equations we solve and shows the impact of various parameters (such as temperature-dependent conductivity) on model results.

> **Warning**
>
> Code users are fully responsible for the results they publish. There are many things that can go wrong with numerical modelling, even if you use a well-benchmarked code (too low resolution, don't check timestep convergence, poor nonlinear convergence, used beyond what the software was developed for, etc. etc. - we have seen many epic failures over the years). If you want us to double-check, you can send us your manuscript (and input file!) before you submit.
