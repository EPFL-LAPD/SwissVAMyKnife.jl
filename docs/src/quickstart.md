# Quick start

## Print a gear
All settings are in a JSON file, here [`gear.json`](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/blob/main/examples/gear.json) from the folder `examples`. 
[Config files](config.md) explains all of them.

```@example quick
using SwissVAMyKnife
folder = joinpath(pkgdir(SwissVAMyKnife), "examples") # hide

config = load_config(joinpath(folder, "gear.json"))
nothing # hide
```

Single values can be changed without a new file:
```@example quick
config = load_config(joinpath(folder, "gear.json"), "n_steps" => 20, "projector.n_patterns" => 120)
config = PrintConfig(; config.vial, config.projector, config.sensor, config.target, config.loss, config.n_steps) # hide
nothing # hide
```

Calculate the patterns:
```@example quick
result = optimize(config; verbose=false)
```

This uses all threads of the CPU, if Julia was started with `julia -t auto`. For an Nvidia GPU:
```julia
using CUDA

result = optimize(config; backend=CuArray)
```

How much memory is required? Mainly 16 arrays with the size of the patterns, where only the pixels count which can reach the object. For example, 
400 × 400 pixels and 400 patterns are up to 4 GB. A shorter memory of the optimizer needs less, e.g. `"optimizer.m" => 3` for 12 arrays.

## Look at the result
`result.patterns` has the size `(resx, n_patterns, resy)`. The first image is `result.patterns[:, 1, :]`, and its first row is at the top.

```@example quick
using Plots
gray(x; kwargs...) = heatmap(x; aspect_ratio=:equal, color=:grays, axis=false, grid=false, kwargs...)

plot(gray(result.patterns[:, 1, :]'; yflip=true, title="pattern 1"),
     gray(result.patterns[:, 31, :]'; yflip=true, title="pattern 31"); layout=(1, 2), size=(800, 200))
```

`result.dose` is the absorbed dose with the size `(resx, resy, resz)` of the sensor, and `result.target` the object.
```@example quick
z = 30
threshold = metrics(result)["best_threshold"]
plot(gray(result.target[:, :, z]'; title="target"),
     gray(result.dose[:, :, z]'; title="dose"),
     gray(result.dose[:, :, z]' .> threshold; title="print"); layout=(1, 3), size=(900, 270))
```

For a good print, one threshold separates the dose of the object from the dose of all other voxels:
```@example quick
bins = 0:0.01:1.1
voxels(dose) = [count(d -> b ≤ d < b + step(bins), dose) for b in bins]
# 0 does not exist on a logarithmic axis
steps!(p, dose; kwargs...) = plot!(p, bins, max.(voxels(dose), 0.5); seriestype=:steppost, linewidth=2, kwargs...)

p = plot(; yscale=:log10, ylims=(1, Inf), xlabel="dose", ylabel="number of voxels", legend=:top)
steps!(p, result.dose[.!result.target]; label="void")
steps!(p, result.dose[result.target]; label="object")
vline!([threshold]; label="threshold", color=:black)
```

## Save the result
```julia
# the same files as Dr.TVAM: patterns.npz, final.npy, target.npy, output_metrics.json, ...
save_results("output", result)

# images for the projector
save_patterns("output/patterns", result.patterns)
```
If the config contains `"output": "folder"`, `optimize` already calls `save_results`.

## Only simulate
What is the dose of patterns which already exist, for example if the refractive index is different?
```@example quick
wrong_index = load_config(joinpath(folder, "gear.json"), "projector.n_patterns" => 120, "vial.medium.ior" => 1.40)
dose = simulate(wrong_index, result.patterns)

plot(gray(result.dose[:, :, z]'; title="resin with n = 1.4849"),
     gray(dose[:, :, z]'; title="resin with n = 1.40"); layout=(1, 2), size=(700, 300))
```
`load_patterns("patterns.npz")` loads saved patterns, also those of Dr.TVAM.

## Without JSON
All settings can be defined in Julia, and the target can be any 3D array:
```@example quick
sensor = Sensor(scalex=4, scaley=4, scalez=2, resx=100, resy=100, resz=50)
sphere = [hypot(x, y, 2z) < 1.5 for x in range(-2, 2, 100), y in range(-2, 2, 100), z in range(-1, 1, 50)]

config = PrintConfig(;
    vial = IndexMatchedVial(r=5, medium=Medium(ior=1.48, extinction=0.1)),
    projector = CollimatedProjector(n_patterns=60, resx=100, resy=50, pixel_size=0.04),
    sensor, target = sphere, loss = ThresholdLoss(tl=0.8, tu=0.95), n_steps = 15)

optimize(config; verbose=false)
```

## Command line
With Julia 1.12 or newer:
```bash
julia -t auto -m SwissVAMyKnife config.json -D n_steps=20 -D output=results --backend cuda
```
Each call has to load and compile the package. For several prints, a script or the REPL is faster.
