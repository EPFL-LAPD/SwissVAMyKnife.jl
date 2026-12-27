"""
Result of [`optimize`](@ref).

* `patterns`: size `(resx, n_patterns, resy)`, see [`simulate`](@ref) for the units
* `dose`: size of the sensor `(resx, resy, resz)`
* `target`: the voxelized object
* `loss`: the loss before each step, and at the end
* `time`: duration of the optimization in seconds, without loading and voxelization
* `config`: the settings
"""
struct PrintResult{C}
    patterns::Array{Float32, 3}
    dose::Array{Float32, 3}
    target::Array{Bool, 3}
    loss::Vector{Float64}
    time::Float64
    config::C
end

function Base.show(io::IO, ::MIME"text/plain", result::PrintResult)
    m = metrics(result)
    println(io, "PrintResult: $(size(result.patterns, 2)) patterns with $(size(result.patterns, 1)) × $(size(result.patterns, 3)) pixels, ", 
            join(size(result.dose), " × "), " voxels")
    println(io, "  loss:       ", round(first(result.loss); sigdigits=5), " → ", round(last(result.loss); sigdigits=5), 
            " in $(length(result.loss) - 1) steps and $(round(result.time; digits=2)) s")
    println(io, "  IoU:        ", round(m["iou"]; digits=4), " at the threshold ", round(m["best_threshold"]; digits=3))
    print(io, "  efficiency: ", round(m["efficiency"]; digits=4))
end

"""
    optimize(config; backend=Array, verbose=true, patterns=nothing)

Find the patterns such that the dose is high within the target and low everywhere else.
`config` is the path to a JSON file (see [`load_config`](@ref)) or a [`PrintConfig`](@ref).

* `backend` is the type of the arrays, e.g. `CuArray` to use an Nvidia GPU with CUDA.jl. By default all threads of the CPU are used.
* `patterns` are the patterns at the beginning, by default they are 0
* `verbose=true` shows a progress bar

The result contains `patterns`, `dose`, `target` and `loss`. If the config contains `output`, it is also saved in this folder, 
see [`save_results`](@ref).

# Example
```julia
using SwissVAMyKnife, CUDA

result = optimize("config.json"; backend=CuArray)
```
"""
optimize(file::AbstractString; kwargs...) = optimize(load_config(file); kwargs...)

function optimize(config::PrintConfig; backend=Array, verbose=true, patterns=nothing)
    target = voxelize(config.target, config.sensor)
    any(target) || throw(ArgumentError("no voxel of the sensor is inside of the target. Is the target outside of the sensor?"))

    # Only the part of the patterns which reaches the object is required, the rest stays dark
    columns, slices = _active_region(config, target)
    system = PrintSystem(config, columns, slices; backend)
    part = (columns, :, system.rows)
    extrema(Iterators.flatten(last.(system.layers))) == (1, length(slices)) || @warn "the target is higher than the projector"

    x = empty_patterns(system)
    isnothing(patterns) || (x = _to_backend(system, max.(view(patterns, part...), 0)))
    target_part = system.backend(target[:, :, slices])
    progress = Progress(config.n_steps; enabled=verbose, desc="Optimizing patterns: ")
    seconds = @elapsed loss = _optimize!(x, system, target_part, config, config.optimizer; progress)

    # the dose of all slices
    result_patterns = zeros(Float32, config.projector.resx, config.projector.n_patterns, config.projector.resy)
    result_patterns[part...] = Array(x)
    dose = zeros(Float32, size(config.sensor))
    dose[:, :, slices] = Array(simulate!(_empty_volume(system), system, x))

    result = PrintResult(result_patterns, dose, target, loss, seconds, config)
    isnothing(config.output) || save_results(config.output, result)
    return result
end

# Columns of the projector with rays through the object, and slices of the sensor with the object
function _active_region(config, target)
    (; vial, projector, sensor) = config
    dx, dy, _ = voxel_size(sensor)
    r_max = 0.0
    for y in axes(target, 2), x in axes(target, 1)
        if any(view(target, x, y, :))
            r_max = max(r_max, hypot((abs(x - (sensor.resx + 1) / 2) + 0.5) * dx, (abs(y - (sensor.resy + 1) / 2) + 0.5) * dy))
        end
    end
    active = filter(1:projector.resx) do c
        p, _, T = refract(vial, (c - (projector.resx + 1) / 2) * projector.pixel_size)
        return T > 0 && abs(p) ≤ r_max
    end
    isempty(active) && throw(ArgumentError("the rays of the projector do not reach the target"))
    slices = findall(z -> any(view(target, :, :, z)), axes(target, 3))
    return first(active):last(active), first(slices):last(slices)
end

# L-BFGS, see chapter 7.2 of Nocedal and Wright, "Numerical Optimization". The patterns are set to ≥ 0 after each step
function _optimize!(x, system::PrintSystem, target, config, optimizer::LBFGS; progress)
    (; loss, n_steps) = config
    # sizes for `reduction="mean"`
    n_voxels = prod(size(config.sensor))
    n_pixels = config.projector.resx * config.projector.resy * config.projector.n_patterns
    scale = _scale(loss, n_voxels)
    voxel_loss, voxel_gradient = _voxel_loss(loss, scale), _voxel_gradient(loss, scale)

    sinogram = _empty_sinogram(system)
    dose, dose_step = _empty_volume(system), _empty_volume(system)
    gradient, step = similar(x), similar(x)
    x_old, gradient_old = similar(x), similar(x)
    # (Δx, Δgradient, dot(Δx, Δgradient)) of the previous steps, the last one is the newest
    history = Tuple{typeof(x), typeof(x), Float64}[]
    losses = Float64[]

    total_loss() = _sum(voxel_loss, dose, target) + _pattern_loss(loss, x, n_pixels)

    for i in 1:n_steps
        simulate!(dose, system, x, sinogram)
        push!(losses, total_loss())
        next!(progress; showvalues=[("loss", round(last(losses); sigdigits=5))])
        last(losses) == 0 && break

        # `dose_step` is only used as a buffer here
        _map!(voxel_gradient, dose_step, dose, target)
        project!(gradient, system, dose_step, sinogram)
        _add_pattern_gradient!(gradient, loss, x, n_pixels)

        i > 1 && _update_history!(history, optimizer.m, x, x_old, gradient, gradient_old)
        copyto!(x_old, x)
        copyto!(gradient_old, gradient)

        _direction!(step, gradient, history)
        slope = Float64(dot(gradient, step))
        # the dose is linear in the patterns
        simulate!(dose_step, system, step, sinogram)

        α = _line_search(last(losses), slope, optimizer.search_it) do α
            _step_loss(voxel_loss, dose, dose_step, target, α) + _step_pattern_loss(loss, x, step, α, n_pixels)
        end
        _take_step!(x, step, α)
    end
    finish!(progress)

    if last(losses) != 0
        simulate!(dose, system, x, sinogram)
        push!(losses, total_loss())
    end
    return losses
end

# reduce the step size until the loss decreases enough (Armijo condition)
function _line_search(step_loss::F, loss, slope, n) where F
    α = 1f0
    for _ in 1:n
        step_loss(α) ≤ loss + 1e-4 * α * slope && break
        α /= 2
    end
    return α
end

_take_step!(x, step, α) = _map!((x, s) -> max(x + α * s, 0f0), x, x, step)

_step_loss(voxel_loss::F, dose, dose_step, target, α) where F = _sum((d, s, t) -> voxel_loss(d + α * s, t), dose, dose_step, target)

function _step_pattern_loss(loss, x, step, α, n)
    _sparsity(loss) == 0 && return 0.0
    w, M = Float32(_sparsity(loss) * _scale(loss, n)), Float32(loss.M)
    return _sum((p, s) -> w * abs(p + α * s)^M, x, step)
end

function _update_history!(history, m, x, x_old, gradient, gradient_old)
    # reuse the oldest arrays
    Δx, Δg = length(history) == m ? popfirst!(history)[1:2] : (similar(x), similar(x))
    _map!(-, Δx, x, x_old)
    _map!(-, Δg, gradient, gradient_old)
    product = Float64(dot(Δx, Δg))
    # without curvature, the step does not contain any information
    product > 0 && push!(history, (Δx, Δg, product))
    return history
end

function _direction!(step, gradient, history)
    copyto!(step, gradient)
    a = zeros(length(history))
    for i in reverse(eachindex(history))
        Δx, Δg, product = history[i]
        a[i] = dot(Δx, step) / product
        axpy!(-Float32(a[i]), Δg, step)
    end
    if !isempty(history)
        _, Δg, product = last(history)
        rmul!(step, Float32(product / dot(Δg, Δg)))
    end
    for i in eachindex(history)
        Δx, Δg, product = history[i]
        b = dot(Δg, step) / product
        axpy!(Float32(a[i] - b), Δx, step)
    end
    rmul!(step, -1f0)
    return step
end
