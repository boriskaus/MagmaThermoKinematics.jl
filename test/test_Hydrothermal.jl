# Depth-dependent conductivity laws, and the hydrothermal conductivity of GeoParams (≥ 0.10.4)
using Test
using MagmaThermoKinematics, JLArrays
using MagmaThermoKinematics: depth_below_surface, limit_timestep_hydrothermal!
import GeoParams: compute_conductivity
using GeoParams.MaterialParameters.Conductivity: AbstractConductivity
JLArrays.allowscalar(false)
MagmaThermoKinematics.KernelAbstractions.synchronize(::JLArrays.JLBackend) = nothing

# k = k0 (1 + z/h), as a law with a `krock` field it takes part in the time step limit
struct DepthConductivity{T} <: AbstractConductivity{T}
    krock::T
    h::T
end
(s::DepthConductivity)(; T, z, kwargs...) = s.krock * (1 + z / s.h)
(s::DepthConductivity)(args) = s(; args...)
compute_conductivity(s::DepthConductivity, args) = s(args)

material(law; Phase = 1) = SetMaterialParams(
    Name = "Rock", Phase = Phase, Density = ConstantDensity(ρ = 2700kg / m^3), HeatCapacity = ConstantHeatCapacity(Cp = 1000J / kg / K),
    LatentHeat = ConstantLatentHeat(Q_L = 0J / kg), Conductivity = law
)

# conductivity and temperature after steps of the solver, in a box of 10 km depth with `nair` cells of air in the first half of the columns
function run_steps(law, N; nair = 0, backend = CPU(), FT = Float64, nt = 1, dt = 1.0e9, solver = :implicit_enthalpy, Tbot = 300.0)
    Num = NumParam(; Nx = N[1], Ny = length(N) == 3 ? N[2] : 0, Nz = N[end], W = 1.0e4, L = length(N) == 3 ? 1.0e4 : 0.0, H = 1.0e4, solver, backend, FloatType = FT, convergence = FT == Float32 ? 1.0e-4 : 1.0e-7, apt_tol = FT == Float32 ? 1.0e-5 : 1.0e-9)
    Grid = CreateGrid(size = N, extent = ntuple(_ -> 1.0e4, length(N)))
    Arrays = MagmaThermoKinematics.MTK_GMG.MTK_initialize_arrays(Num)
    length(N) == 2 ? GridArray!(Arrays.R, Arrays.Z, Grid) : GridArray!(Arrays.X, Arrays.Y, Arrays.Z, Grid)
    Arrays.T .= FT(-Tbot / 1.0e4) .* Arrays.Z
    Arrays.Tnew .= Arrays.T
    P = ones(Int64, N)
    nair > 0 && (selectdim(selectdim(P, length(N), (N[end] - nair + 1):N[end]), 1, 1:(N[1] ÷ 2)) .= 0)
    Phases = similar(Arrays.T, Int64)
    copyto!(Phases, P)
    Mat = (material(law), material(ConstantConductivity(k = 3Watt / m / K); Phase = 0))
    for _ in 1:nt
        Nonlinear_Diffusion_step!(Arrays, Mat, Phases, Grid, dt, Num)
        Arrays.T .= Arrays.Tnew
    end
    return (; Kc = Array(Arrays.Kc), T = Array(Arrays.T), Z = Array(Arrays.Z), Phases = P)
end

@testset "depth below the surface" begin
    Z = repeat(reshape(collect(-400.0:100.0:100.0), 1, :), 4, 1)          # model top 100 m above z = 0
    Phases = ones(Int64, size(Z))
    Phases[2, 6] = 0                # surface at z = 0
    Phases[3, 4:6] .= 0             # valley: topmost rock cell at -200 m
    Phases[4, :] .= 0               # only air
    Phases[1, 3] = 0                # a cavity below the surface is not air above the rock
    for (A, P) in ((Z, Phases), (JLArray(Z), JLArray(Phases)), (Float32.(Z), Int32.(Phases)))
        d = Array(similar(A) .= depth_below_surface(A, P))
        @test eltype(d) === eltype(A)
        @test d[1, :] == -Z[1, :]
        @test d[2, :] == -Z[2, :]
        @test d[3, :] == -200 .- Z[3, :]
        @test d[4, :] == -Z[4, :]
    end
    P2 = copy(Phases); P2[P2 .== 0] .= 7
    @test collect(depth_below_surface(Z, P2, 7)) == collect(depth_below_surface(Z, Phases))
    @test depth_below_surface(Z, Phases)[CartesianIndex(3, 1)] == 200.0
end

@testset "depth-dependent conductivity in the solver" begin
    law = DepthConductivity(3.0, 1.0e4)
    for N in ((8, 21), (6, 5, 21)), nair in (0, 4)
        r = run_steps(law, N; nair)
        dz = 1.0e4 / (N[end] - 1)
        for I in CartesianIndices(r.Kc)
            covered = I[1] <= N[1] ÷ 2                                    # columns below air
            depth = -r.Z[I] - (covered ? nair * dz : 0.0)
            @test r.Kc[I] ≈ (r.Phases[I] == 0 ? 3.0 : 3.0 * (1 + depth / 1.0e4))
        end
        jl = run_steps(law, N; nair, backend = JLArrays.JLBackend())
        @test jl.Kc ≈ r.Kc && jl.T ≈ r.T
    end
    r32 = run_steps(DepthConductivity(3.0f0, 1.0f4), (8, 21); nair = 4, FT = Float32)
    @test eltype(r32.Kc) === Float32
    @test r32.Kc ≈ run_steps(law, (8, 21); nair = 4).Kc
end

@testset "time step of the explicit solver" begin
    mats = (material(DepthConductivity(24.0, 1.0e4)), material(ConstantConductivity(); Phase = 2))
    Num = NumParam(Nx = 21, Nz = 21)
    dt, nt = Num.dt, Num.nt
    limit_timestep_hydrothermal!(Num, mats)
    @test Num.κ_time ≈ 24 / 2.7e6
    @test Num.dt ≈ dt * 3.3 / 24
    @test Num.nt == floor(Int, Num.maxTime / Num.dt) > nt
    @test limit_timestep_hydrothermal!(NumParam(Nx = 21, Nz = 21), mats[2:2]).dt == dt                                          # other materials
    @test limit_timestep_hydrothermal!(NumParam(Nx = 21, Nz = 21, solver = :implicit_enthalpy), mats).dt == dt                  # no limit
    Num = NumParam(Nx = 21, Nz = 21, dt = 2dt)
    @test_logs (:warn, r"stability limit") limit_timestep_hydrothermal!(Num, mats)
    @test Num.dt == 2dt                                                                                                         # set by the user
end

if isdefined(GeoParams, :Hydrothermal_Conductivity)
    @testset "Hydrothermal_Conductivity" begin
        # steady state: q = ΔT/∫dz/k, with k = k0 Nu0^(1 - z/Zh) above Zh (T < T_low everywhere) and k0 below
        k0, Nu0, Zh, H, ΔT = 3.0, 8.0, 5.0e3, 1.0e4, 300.0
        law = Hydrothermal_Conductivity(krock = ConstantConductivity(k = k0 * Watt / m / K), Nu0 = Nu0, Z_h = Zh * m)
        R(z) = z < Zh ? Zh / (k0 * log(Nu0)) * (Nu0^(z / Zh - 1) - 1 / Nu0) : Zh / (k0 * log(Nu0)) * (1 - 1 / Nu0) + (z - Zh) / k0
        for N in ((5, 101), (4, 4, 101))
            r = run_steps(law, N; nt = 20, dt = 1.0e14)
            exact = @. ΔT * R(-r.Z) / R(H)
            @test maximum(abs, r.T .- exact) < 0.2
        end
        # the steps of the explicit solver converge to those of the implicit one
        ex = run_steps(law, (5, 41); nt = 400, dt = 1.0e9, solver = :explicit)
        im = run_steps(law, (5, 41); nt = 400, dt = 1.0e9)
        @test maximum(abs, ex.T .- im.T) < 0.1
        @test maximum(abs, ex.T .+ 0.03 .* ex.Z) > 1                     # the geotherm has changed

        # a sill cools faster below permeable crust, with a time step that is adapted to the conductivity
        function cooled(law; solver)
            Mat = (
                SetMaterialParams(
                    Name = "Rock", Phase = 1, Density = ConstantDensity(ρ = 2700kg / m^3), HeatCapacity = ConstantHeatCapacity(Cp = 1000J / kg / K),
                    LatentHeat = ConstantLatentHeat(Q_L = 3.0e5J / kg), Conductivity = law, Melting = SmoothMelting(MeltingParam_4thOrder())
                ),
            )
            Num = NumParam(; Nx = 41, Nz = 41, W = 1.0e4, H = 1.0e4, maxTime_Myrs = 0.02, Geotherm = 0.03, Output_VTK = false, print_injections = false, solver)
            sill = CylindricalDikeTopAccretion(Center = Point2(0.0, -3.0e3) * m, W = 6.0e3 * m, H = 1.0e3 * m)
            Dikes = SillParams(sill = sill, InjectionInterval_year = 1.0e9, SillPhase = 1, nTr_dike = 10)
            _, Arrays, = redirect_stdout(() -> MTK_GeoParams(Mat, Num, Dikes), devnull)
            return maximum(Arrays.T)
        end
        rock = ConstantConductivity()
        T_rock = cooled(rock; solver = :explicit)
        T_explicit, T_implicit = (cooled(Hydrothermal_Conductivity(krock = rock); solver) for solver in (:explicit, :implicit_enthalpy))
        @test T_explicit < T_rock - 50
        @test T_explicit ≈ T_implicit rtol = 0.02
    end
end
