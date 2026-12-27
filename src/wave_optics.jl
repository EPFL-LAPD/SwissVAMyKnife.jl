"""
    WavePrintConfig(; sensor, wavelength, angles, target, loss=ThresholdLoss(), optimizer=LBFGS(), n_steps=30, output=nothing, depth)

All settings of a print with coherent light, for [`optimize`](@ref) and [`simulate`](@ref). It takes the diffraction into account, which is important for features of a few µm.
See [Wechsler et al. 2024](https://doi.org/10.1364/OE.521322).

* `sensor`: the simulated volume, a [`Sensor`](@ref) with the same size in x and y. The patterns have the size `(resx, n_patterns, resz)`, with the pixel size of the voxels.
* `wavelength`: wavelength **within the resin** in mm, so the vacuum wavelength divided by the refractive index
* `angles`: angles of the patterns in radians. Half a rotation is enough, because light from the opposite side gives the same dose.
* `target`: a [`Target`](@ref) or an array with the size of the sensor
* `depth`: distance between the first and the last voxel along the direction of the light, by default `scalex * (resx - 1) / resx`

The patterns are the amplitude of the field in the plane of the rotational axis, with a constant phase. The projected intensity is `patterns .^ 2`. 
The dose is the average intensity of all angles. Absorption and refraction at the vial are not supported.
"""
Base.@kwdef struct WavePrintConfig{T, L <: Loss, A <: AbstractVector}
    sensor::Sensor
    wavelength::Float64
    angles::A
    target::T
    loss::L = ThresholdLoss()
    optimizer::LBFGS = LBFGS()
    n_steps::Int = 30
    output::Union{Nothing, String} = nothing
    depth::Float64 = sensor.scalex * (sensor.resx - 1) / sensor.resx

    function WavePrintConfig(sensor, wavelength, angles::A, target::T, loss::L, optimizer, n_steps, output, depth) where {T, L, A}
        sensor.resx == sensor.resy || throw(ArgumentError("the sensor needs the same size in x and y"))
        wavelength > 0 && depth > 0 && n_steps > 0 || throw(ArgumentError("`wavelength`, `depth` and `n_steps` have to be positive"))
        isempty(angles) && throw(ArgumentError("at least one angle is required"))
        _check_target(target, sensor)
        return new{T, L, A}(sensor, wavelength, angles, target, loss, optimizer, n_steps, output, depth)
    end
end


"""
    WaveSystem(config::WavePrintConfig; backend=Array, max_memory=2^29)

Everything to calculate the dose of coherent light. `max_memory` in bytes limits the largest array: the depths are calculated in several batches, 
so also large volumes fit on small GPUs.
"""
struct WaveSystem{C, B, V, R, F, F3, T, P, P3}
    config::C
    backend::B
    # squared frequencies times wavelength, for the zero-padded pattern. One is a column, the other one a row
    f²_x::V
    f²_z::R
    # Distances to the plane of the pattern. For real patterns, the intensity is the same in front and behind of it
    depths::Vector{Float32}
    field::F
    # fields in several depths
    fields::F3
    # intensity of a single pattern, size (resx, resz, depths)
    beam::T
    plan::P
    plan_fields::P3
end

function WaveSystem(config::WavePrintConfig; backend=Array, max_memory=2^29)
    (; sensor, wavelength, depth) = config
    N, Nz = sensor.resx, sensor.resz
    # distance of the voxels to the axis
    all_depths = N == 1 ? [0.0] : ((1:N) .- (N + 1) / 2) .* depth ./ (N - 1)
    depths = Float32.(abs.(all_depths[1:cld(N, 2)]))

    f²(n, L) = Float32.((fftfreq(2n, n / L) .* wavelength) .^ 2)
    f²_x = backend(f²(N, sensor.scalex))
    f²_z = backend(collect(f²(Nz, sensor.scalez)'))

    batch = clamp(max_memory ÷ (sizeof(ComplexF32) * 4 * N * Nz), 1, length(depths))
    field = similar(f²_x, ComplexF32, (2N, 2Nz))
    fields = similar(f²_x, ComplexF32, (2N, 2Nz, batch))
    beam = similar(f²_x, Float32, (N, Nz, length(depths)))
    return WaveSystem(config, backend, f²_x, f²_z, depths, field, fields, beam, plan_fft!(field, (1, 2)), plan_fft!(fields, (1, 2)))
end

_pattern_size(system::WaveSystem) = (system.config.sensor.resx, length(system.config.angles), system.config.sensor.resz)
_volume_size(system::WaveSystem) = size(system.config.sensor)
_empty_like(system::WaveSystem) = similar(system.beam, (0, 0, 0))
_empty_volume(system::WaveSystem) = fill!(similar(system.beam, _volume_size(system)), 0)
empty_patterns(system::WaveSystem) = fill!(similar(system.beam, _pattern_size(system)), 0)


# Transfer function of the angular spectrum method. The band limit avoids aliasing (Matsushima and Shimobaba 2009), here with a smooth edge.
# `limit_x` and `limit_z` are `(2 * distance between two frequencies)^2`
@inline function _transfer(f²_x, f²_z, z, λ, limit_x, limit_z)
    f² = f²_x + f²_z
    # evanescent waves
    f² < 1 || return zero(ComplexF32)
    W = _smooth_edge(f²_x * (limit_x * z^2 + 1) + f²_z) * _smooth_edge(f²_z * (limit_z * z^2 + 1) + f²_x)
    # without the constant phase `2π * z / λ`, which would reduce the accuracy
    return W * cis(-2 * Float32(π) * z / λ * f² / (1 + sqrt(1 - f²)))
end
@inline _smooth_edge(x) = sin(Float32(π) / 2 * clamp((1 - x) * 5, 0f0, 1f0))^2

# multiply with the transfer function for the depths of one batch
function _apply_transfer!(f::F, fields, spectrum, system, batch) where F
    (; sensor, wavelength) = system.config
    λ = Float32(wavelength)
    # The padded field has twice the size
    limit_x, limit_z = Float32(1 / sensor.scalex^2), Float32(1 / sensor.scalez^2)
    n = size(system.fields, 3)
    # unused fields of the last batch get the depth 0
    z = [i ≤ length(batch) ? system.depths[batch[i]] : 0f0 for i in 1:n]
    z = reshape(system.backend(z), 1, 1, :)
    fields .= f.(spectrum, _transfer.(system.f²_x, system.f²_z, z, λ, limit_x, limit_z))
    return fields
end

_batches(system) = Iterators.partition(eachindex(system.depths), size(system.fields, 3))

# spectrum of the i-th pattern
function _pattern_spectrum!(system, patterns, i)
    N, _, Nz = size(patterns)
    fill!(system.field, 0)
    # the first row of the pattern is at the top
    @views system.field[1:N, 1:Nz] .= patterns[:, i, Nz:-1:1]
    return system.plan * system.field
end

function simulate!(dose, system::WaveSystem, patterns)
    _check_size(system, dose, patterns)
    (; fields, beam, plan_fields, config) = system
    N, Nz, _ = size(beam)
    fill!(dose, 0)
    for (i, α) in enumerate(config.angles)
        spectrum = _pattern_spectrum!(system, patterns, i)
        for batch in _batches(system)
            _apply_transfer!(*, fields, spectrum, system, batch)
            plan_fields \ fields
            @views beam[:, :, batch] .= abs2.(fields[1:N, 1:Nz, 1:length(batch)])
        end
        _rotate_add!(dose, beam, α, 1f0 / length(config.angles))
    end
    return dose
end

"""
    simulate(system::WaveSystem, patterns)
    simulate(config::WavePrintConfig, patterns; backend=Array)

The average intensity of all patterns with the size `(resx, n_patterns, resz)` for coherent light. The patterns contain the amplitude.
"""
simulate(system::WaveSystem, patterns) = Array(simulate!(_empty_volume(system), system, _to_backend(system, patterns)))
simulate(config::WavePrintConfig, patterns; backend=Array) = simulate(WaveSystem(config; backend), patterns)

"""
    pattern_gradient!(gradient, system::WaveSystem, patterns, volume)

The gradient with respect to the `patterns`, if `volume` is the gradient with respect to the dose.
"""
function pattern_gradient!(gradient, system::WaveSystem, patterns, volume)
    _check_size(system, volume, patterns)
    (; field, fields, beam, plan, plan_fields, config) = system
    N, Nz, _ = size(beam)
    sum_spectrum = similar(field, (size(field)..., 1))
    for (i, α) in enumerate(config.angles)
        fill!(beam, 0)
        _rotate_adjoint_add!(beam, volume, α, 1f0 / length(config.angles))
        spectrum = _pattern_spectrum!(system, patterns, i)
        fill!(sum_spectrum, 0)
        for batch in _batches(system)
            n = length(batch)
            _apply_transfer!(*, fields, spectrum, system, batch)
            plan_fields \ fields
            # derivative of abs2, outside of the volume the gradient is 0
            @views fields[1:N, 1:Nz, 1:n] .*= 2 .* beam[:, :, batch]
            fields[N+1:end, :, :] .= 0
            fields[1:N, Nz+1:end, :] .= 0
            fields[:, :, n+1:end] .= 0
            plan_fields * fields
            _apply_transfer!((x, H) -> x * conj(H), fields, fields, system, batch)
            Base.mapreducedim!(identity, +, sum_spectrum, fields)
        end
        field .= dropdims(sum_spectrum; dims=3)
        plan \ field
        @views gradient[:, i, Nz:-1:1] .= real.(field[1:N, 1:Nz])
    end
    return gradient
end


# Position (x, y) in the coordinates of a beam from the angle α, and the weights for the bilinear interpolation. Same directions as for the ray optics
@inline function _beam_position(x, y, sinα, cosα, center, N)
    px, py = x - center, y - center
    column = cosα * py - sinα * px + center
    depth = -cosα * px - sinα * py + center
    inside = 1 ≤ column ≤ N && 1 ≤ depth ≤ N
    c, d = clamp(unsafe_trunc(Int32, column), Int32(1), Int32(N - 1)), clamp(unsafe_trunc(Int32, depth), Int32(1), Int32(N - 1))
    return inside, c, d, column - c, depth - d
end

# index of the depth in front of or behind the axis
@inline _symmetric(d, N) = min(d, N + 1 - d)

@kernel function _rotate_kernel!(dose, @Const(beam), sinα, cosα, center, N, weight)
    x, y, z = @index(Global, NTuple)
    inside, c, d, wc, wd = _beam_position(x, y, sinα, cosα, center, N)
    if inside
        d₁, d₂ = _symmetric(d, N), _symmetric(d + 1, N)
        @inbounds dose[x, y, z] += weight * ((1 - wd) * ((1 - wc) * beam[c, z, d₁] + wc * beam[c + 1, z, d₁]) + 
                                             wd * ((1 - wc) * beam[c, z, d₂] + wc * beam[c + 1, z, d₂]))
    end
end

@kernel function _rotate_adjoint_kernel!(beam, @Const(volume), sinα, cosα, center, N, weight)
    x, y, z = @index(Global, NTuple)
    inside, c, d, wc, wd = _beam_position(x, y, sinα, cosα, center, N)
    if inside
        d₁, d₂ = _symmetric(d, N), _symmetric(d + 1, N)
        @inbounds begin
            v = weight * volume[x, y, z]
            @atomic beam[c, z, d₁] += (1 - wd) * (1 - wc) * v
            @atomic beam[c + 1, z, d₁] += (1 - wd) * wc * v
            @atomic beam[c, z, d₂] += wd * (1 - wc) * v
            @atomic beam[c + 1, z, d₂] += wd * wc * v
        end
    end
end

function _rotate!(kernel, out, in, volume, α, weight)
    N = size(volume, 1)
    sinα, cosα = Float32.(sincos(Float64(α)))
    kernel(get_backend(out))(out, in, sinα, cosα, Float32((N + 1) / 2), N, weight; ndrange=size(volume))
    KernelAbstractions.synchronize(get_backend(out))
    return out
end
_rotate_add!(dose, beam, α, weight) = _rotate!(_rotate_kernel!, dose, beam, dose, α, weight)
_rotate_adjoint_add!(beam, volume, α, weight) = _rotate!(_rotate_adjoint_kernel!, beam, volume, volume, α, weight)


function optimize(config::WavePrintConfig; backend=Array, verbose=true, patterns=nothing)
    target = voxelize(config.target, config.sensor)
    any(target) || throw(ArgumentError("no voxel of the sensor is inside of the target. Is the target outside of the sensor?"))
    system = WaveSystem(config; backend)
    dose = _empty_volume(system)
    device_target = backend(target)
    x = fill!(empty_patterns(system), 1)
    if isnothing(patterns)
        # Only pixels which reach the object are bright at the beginning, otherwise the void regions get more light than necessary
        volume = Float32.(device_target)
        x .= max.(pattern_gradient!(similar(x), system, x, volume), 0f0)
        simulate!(dose, system, x)
        # The dose is quadratic in the patterns. The average in the object should be 1
        average = Float32(_sum((d, t) -> t * d, dose, device_target) / count(target))
        x ./= sqrt(average)
        dose ./= average
    else
        copyto!(x, _to_backend(system, max.(patterns, 0)))
        simulate!(dose, system, x)
    end
    progress = Progress(config.n_steps; enabled=verbose, desc="Optimizing patterns: ")
    seconds = @elapsed loss = _optimize!(x, dose, system, device_target, config; progress)
    result = PrintResult(Array(x), Array(dose), target, loss, seconds, config)
    isnothing(config.output) || save_results(config.output, result)
    return result
end

# L-BFGS as for the ray optics, but the dose is not linear in the patterns. So each step size requires a simulation, which is also used for the next step
function _optimize!(x, dose, system::WaveSystem, target, config; progress)
    (; loss, optimizer, n_steps) = config
    n_pixels = length(x)
    scale = _scale(loss, length(dose))
    voxel_loss, voxel_gradient = _voxel_loss(loss, scale), _voxel_gradient(loss, scale)
    total_loss(x) = _sum(voxel_loss, dose, target) + _pattern_loss(loss, x, n_pixels)

    volume = similar(dose)
    gradient, step, x_new = similar(x), similar(x), similar(x)
    x_old, gradient_old = similar(x), similar(x)
    history = Tuple{typeof(x), typeof(x), Float64}[]
    losses = [total_loss(x)]

    for i in 1:n_steps
        last(losses) == 0 && break
        _map!(voxel_gradient, volume, dose, target)
        pattern_gradient!(gradient, system, x, volume)
        _add_pattern_gradient!(gradient, loss, x, n_pixels)
        i > 1 && _update_history!(history, optimizer.m, x, x_old, gradient, gradient_old)
        copyto!(x_old, x)
        copyto!(gradient_old, gradient)

        _direction!(step, gradient, history)
        if isempty(history)
            # the scale of the gradient is unknown
            rmul!(step, Float32(0.3 * sqrt(dot(x, x) / max(dot(step, step), floatmin(Float32)))))
        end

        α, new_loss = 1f0, Inf
        for _ in 1:optimizer.search_it
            _new_patterns!(x_new, x, step, α)
            simulate!(dose, system, x_new)
            new_loss = total_loss(x_new)
            new_loss ≤ last(losses) + 1e-4 * _slope(gradient, x_new, x) && break
            α /= 2
        end
        copyto!(x, x_new)
        push!(losses, new_loss)
        next!(progress; showvalues=[("loss", round(new_loss; sigdigits=5))])
    end
    finish!(progress)
    return losses
end

_new_patterns!(x_new, x, step, α) = _map!((x, s) -> max(x + α * s, 0f0), x_new, x, step)
_slope(gradient, x_new, x) = _sum((g, a, b) -> g * (a - b), gradient, x_new, x)
