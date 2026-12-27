# Creates the reference results of version 0.2.3 for the tests. Run it in the folder of the package with
#   julia +1.10.4 --project=legacy test/version_0.2/create.jl
# Each file contains only the Float32 values, the sizes are written in `test/runtests.jl`
using SwissVAMyKnife, Random, Zygote
using SwissVAMyKnife: AngularSpectrum, fwd_wave

save(name, x) = write(joinpath(@__DIR__, name * ".bin"), collect(Float32, x))

# Wave optics as in `optimize_patterns`, only for cubes. Patterns had the size (height, lateral, angle) and volumes (height, y, x)
N, L, λ = 25, 30f-6, 405f-9 / 1.5f0
angles = range(0, 1f0 * π, 8)[1:end-1]
patterns = rand(Xoshiro(0), Float32, N, N, length(angles))
volume = rand(Xoshiro(1), Float32, N, N, N)
propagate = AngularSpectrum(patterns[:, :, 1] .+ 0im, collect(range(-L / 2, L / 2, N)), λ, L; padding=true)
intensity(x) = abs2.(propagate(x .+ 0im)) ./ length(angles)
dose, pullback = Zygote.pullback(x -> fwd_wave(x, intensity, angles), patterns)
save("wave_patterns", patterns)
save("wave_volume", volume)
save("wave_dose", dose)
save("wave_gradient", pullback(volume)[1])

# OSMO for a ring
N = 32
target = [2 < hypot(x - 17, y - 17) < 9 for x in 1:N, y in 1:N, z in 1:1] .* 1f0
patterns, dose, _ = optimize_patterns(target, ParallelRayOptics(; angles=range(0, 2f0 * π, 41)[1:end-1], DMD_diameter=1f0), OSMO(iterations=10, thresholds=(0.7f0, 0.8f0)))
save("osmo_dose", dose)
println("OSMO patterns ", size(patterns), " dose ", size(dose), " min in ", minimum(dose[target .== 1]), " max out ", maximum(dose[target .== 0]))
