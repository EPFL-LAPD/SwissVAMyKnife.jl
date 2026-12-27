# Compare speed and results with Dr.TVAM. Start `run_drtvam.py` first.
#
#   julia --project=benchmark -t auto benchmark/compare.jl results [cpu]

using CUDA, JSON, LinearAlgebra, NPZ, Printf, SwissVAMyKnife

const folder = ARGS[1]
const backend = "cpu" in ARGS ? Array : CuArray
sync() = backend == CuArray && CUDA.synchronize()

function minimum_time(f, n=5)
    f() # compile
    return minimum(@elapsed((f(); sync())) for _ in 1:n)
end

ms(t) = @sprintf("%.1f ms", 1000t)

println("| Vial | Voxels | Pixels | Simulate | Dr.TVAM | Gradient | Dr.TVAM | $(20) steps | Dr.TVAM | Dr.TVAM, `filter_radon` | Difference of the dose | IoU | Dr.TVAM |")
println("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for entry in JSON.parsefile(joinpath(@__DIR__, "configs.json"))
    path = joinpath(folder, "$(entry["name"])_$(entry["vial"])")
    config = load_config(joinpath(path, "config.json"))
    times = JSON.parsefile(joinpath(path, "times.json"))

    system = PrintSystem(config; backend)
    patterns = backend(load_patterns(joinpath(path, "random_patterns.npz")))
    dose = backend(zeros(Float32, size(config.sensor)))
    t_simulate = minimum_time(() -> simulate!(dose, system, patterns))
    # Dr.TVAM contains a factor 1 / n² for refracted rays
    n = config.vial isa CylindricalVial ? config.vial.medium.ior : 1
    dose_drtvam = permutedims(npzread(joinpath(path, "random_dose.npy"))[:, :, :, 1], (3, 2, 1)) .* n^2
    difference = 100 * norm(Array(dose) .- dose_drtvam) / norm(dose_drtvam)
    t_gradient = minimum_time(() -> project!(patterns, system, dose))
    patterns = dose = nothing

    optimize(config; backend, verbose=false)
    GC.gc(true)
    result = optimize(config; backend, verbose=false)
    iou_drtvam = JSON.parsefile(joinpath(path, "filter_true", "output_metrics.json"))["iou"]
    optimization(key) = haskey(times, key) ? @sprintf("%.2f s", times[key]) : "out of memory"
    println("| ", join((entry["vial"], join(size(config.sensor), "×"), join((config.projector.resx, config.projector.resy, config.projector.n_patterns), "×"),
        ms(t_simulate), ms(times["simulate"]), ms(t_gradient), ms(times["gradient"]), 
        @sprintf("%.2f s", result.time), optimization("optimize_filter_false"), optimization("optimize_filter_true"), 
        @sprintf("%.2f %%", difference), @sprintf("%.4f", metrics(result)["iou"]), @sprintf("%.4f", iou_drtvam)), " | "), " |")
    GC.gc(true)
    backend == CuArray && CUDA.reclaim()
end
