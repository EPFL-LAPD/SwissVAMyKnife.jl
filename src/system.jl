"""
    PrintSystem(config; backend=Array)

Everything which is required to calculate the dose of patterns, see [`simulate`](@ref) and [`project`](@ref). 
`backend` is the type of the arrays, e.g. `CuArray` for the CUDA backend.

    PrintSystem(config, columns, slices; backend=Array)

Only with these columns of the projector, and these slices of the sensor.
"""
struct PrintSystem{C, B, G, A, W, M}
    config::C
    backend::B
    geometry::G
    angles::A
    # absorption per voxel
    μ::Float32
    # intensity of each ray where it enters the sensor, times all constant factors. Size (columns, patterns)
    weights::W
    # voxels within the resin, `nothing` if all of them are
    mask::M
    columns::UnitRange{Int}
    slices::UnitRange{Int}
    # rows of the projector which are used
    rows::UnitRange{Int}
    # rows of the patterns, and the slices which they illuminate
    layers::Vector{NTuple{2, StepRange{Int, Int}}}
end

PrintSystem(config::PrintConfig; kwargs...) = 
    PrintSystem(config, 1:config.projector.resx, 1:config.sensor.resz, 1:config.projector.resy; kwargs...)

function PrintSystem(config::PrintConfig, columns, slices, rows=_rows(config, slices); backend=Array)
    (; vial, projector, sensor) = config
    (; n_patterns, pixel_size) = projector
    dx, _, dz = voxel_size(sensor)
    Nx, Ny, _ = size(sensor)
    half_size = (sensor.scalex, sensor.scaley) ./ 2
    r = radius(vial)
    σ = vial.medium.extinction
    σ > 0 || throw(ArgumentError("the `extinction` of the resin is 0, so it does not absorb any light"))

    # The first pattern comes from the positive x-direction
    angles = (projector.clockwise ? -1 : 1) .* 2π .* (0:n_patterns-1) ./ n_patterns
    rays = [refract(vial, (c - (projector.resx + 1) / 2) * pixel_size) for c in columns]

    # Each ray is defined by two points, in voxels. Rays which don't reach the resin have to miss the sensor
    distance = hypot(Nx, Ny) / 2
    heights = map(rays) do (p, δ, T)
        T == 0 && return (sign(p), sign(p)) .* 10 .* (distance + 1)
        return p / dx / cos(δ) + distance * tan(δ), p / dx / cos(δ) - distance * tan(δ)
    end
    in_height, out_height = Float32.(first.(heights)), Float32.(last.(heights))
    center = ((Nx + 1) / 2, (Ny + 1) / 2)
    parallel = vial isa IndexMatchedVial && length(columns) > 1
    # a range is faster
    geometry = parallel ? RadonParallelRectangle((Nx, Ny), _column_range(columns, projector, dx); center) :
                          RadonFlexibleRectangle((Nx, Ny), in_height, out_height; center, distance)

    # The dose is the absorbed energy per volume. RadonKA sums `length * exp(-μ * depth)` where the depth is measured from the edge of the sensor to the 
    # end of the voxel. It has to be the absorbed fraction `σ * exp(-σ * depth)` in the center of each path, and the depth starts at the vial.
    μ = σ * dx
    constant = config.time * pixel_size^2 / (dx * dx * dz) * dx * σ * exp(μ * _mean_length() / 2)
    weights = zeros(Float32, length(columns), n_patterns)
    for (a, α) in enumerate(angles), (c, (p, δ, T)) in enumerate(rays)
        T == 0 && continue
        # direction of the ray
        β = α + δ
        direction, normal = (-cos(β), -sin(β)), (-sin(β), cos(β))
        s_sensor, s_leave = _enter_leave(direction, normal, p, half_size)
        s_sensor < s_leave || continue
        s_vial = -sqrt(r^2 - p^2)
        weights[c, a] = constant * T * exp(-σ * (s_sensor - s_vial))
    end

    mask = nothing
    if hypot(half_size...) > r
        inside = [hypot((x - center[1]) * dx, (y - center[2]) * dx) < r for x in 1:Nx, y in 1:Ny]
        mask = backend(inside)
    end

    layers = _layers(config, slices, rows)
    illuminated = sort!(collect(Iterators.flatten(last.(layers))))
    n_dark = isempty(illuminated) ? length(slices) : last(illuminated) - first(illuminated) + 1 - length(unique(illuminated))
    n_dark == 0 || @warn "$n_dark slices are not illuminated because the pixels of the projector are larger than the voxels in z. Use a smaller `resz`"
    return PrintSystem(config, backend, geometry, Float32.(angles), Float32(μ), backend(weights), mask, 
                       UnitRange{Int}(columns), UnitRange{Int}(slices), rows, layers)
end

function _column_range(columns, projector, dx)
    step = projector.pixel_size / dx
    start = (first(columns) - (projector.resx + 1) / 2) * step
    return range(Float32(start); step=Float32(step), length=length(columns))
end

# Average length of the path within a pixel, for random rays through it and weighted with the length: ∫l² / ∫l
_mean_length() = 0.9463

# The ray of each pixel stays in the slice where the center of the pixel is. The first row of a pattern is at the top (large z)
function _slice(config, row)
    (; projector, sensor) = config
    z = ((projector.resy + 1) / 2 - row) * projector.pixel_size + sensor.scalez / 2
    # the center of a pixel can be exactly between two slices
    return floor(Int, z / voxel_size(sensor)[3] + 1e-6) + 1
end

# rows of the projector which illuminate the slices
function _rows(config, slices)
    rows = findall(row -> _slice(config, row) in slices, 1:config.projector.resy)
    isempty(rows) && throw(ArgumentError("the projector does not illuminate the target"))
    return first(rows):last(rows)
end

# Several rows can be in the same slice. The n-th layer contains the n-th row of each slice, so no slice is twice in the same layer.
# Layers are split into parts with constant steps. The indices start at 1 for the first element of `rows` and `slices`.
function _layers(config, slices, rows)
    pairs = [(row - first(rows) + 1, _slice(config, row) - first(slices) + 1) for row in rows if _slice(config, row) in slices]
    n_previous = [count(((_, slice),) -> slice == s, @view pairs[1:i-1]) for (i, (_, s)) in enumerate(pairs)]
    layers = NTuple{2, StepRange{Int, Int}}[]
    for n in 0:maximum(n_previous; init=-1)
        layer = pairs[n_previous .== n]
        while !isempty(layer)
            step = length(layer) == 1 ? (1, -1) : layer[2] .- layer[1]
            stop = something(findfirst(i -> layer[i+1] .- layer[i] != step, 1:length(layer)-1), length(layer))
            push!(layers, ntuple(d -> range(layer[1][d]; step=step[d], length=stop), 2))
            layer = layer[stop+1:end]
        end
    end
    return layers
end

_pattern_size(system::PrintSystem) = (length(system.columns), length(system.angles), length(system.rows))
_volume_size(system::PrintSystem) = (system.config.sensor.resx, system.config.sensor.resy, length(system.slices))

"""
    empty_patterns(system)

Patterns which are zero, with the size `(resx, n_patterns, resy)`. `patterns[:, i, :]` is the i-th image, and `patterns[1, i, 1]` its upper left corner.
"""
empty_patterns(system::PrintSystem) = fill!(similar(system.weights, _pattern_size(system)), 0)

_empty_volume(system) = fill!(similar(system.weights, _volume_size(system)), 0)
_empty_sinogram(system) = similar(system.weights, (length(system.columns), length(system.angles), length(system.slices)))

"""
    simulate(system, patterns)
    simulate(config, patterns; backend=Array)

The absorbed dose for `patterns` with the size `(resx, n_patterns, resy)`. The result has the size of the sensor `(resx, resy, resz)`.

A pattern contains the energy per area and time in front of the vial, the dose is the absorbed energy per volume. For example, with patterns in mW/mm² and 
the `time` of the config in s, the dose is in mJ/mm³.
"""
simulate(system::PrintSystem, patterns) = Array(simulate!(_empty_volume(system), system, _to_backend(system, patterns)))
simulate(config::PrintConfig, patterns; backend=Array) = simulate(PrintSystem(config; backend), patterns)

_to_backend(system, x::AbstractArray) = convert(typeof(_empty_like(system)), system.backend(convert(Array{Float32}, Array(x))))
_empty_like(system) = similar(system.weights, (0, 0, 0))

"""
    simulate!(dose, system, patterns, [sinogram])

Same as [`simulate`](@ref) without new arrays. `dose` and `patterns` have to be arrays of the backend.
"""
function simulate!(dose, system::PrintSystem, patterns, sinogram=_empty_sinogram(system))
    _check_size(system, dose, patterns)
    fill!(sinogram, 0)
    for (rows, slices) in system.layers
        @views sinogram[:, :, slices] .+= patterns[:, :, rows] .* system.weights
    end
    backproject!(dose, sinogram, system.angles; system.geometry, system.μ)
    isnothing(system.mask) || (dose .*= system.mask)
    return dose
end

"""
    project(system, volume)

The adjoint of [`simulate`](@ref). The result has the size of the patterns. It is the gradient of a loss with respect to the patterns, 
if `volume` is the gradient with respect to the dose.
"""
project(system::PrintSystem, volume) = Array(project!(empty_patterns(system), system, _to_backend(system, volume)))

"""
    project!(patterns, system, volume, [sinogram])

Same as [`project`](@ref) without new arrays. `volume` is overwritten if the sensor is larger than the vial.
"""
function project!(patterns, system::PrintSystem, volume, sinogram=_empty_sinogram(system))
    _check_size(system, volume, patterns)
    isnothing(system.mask) || (volume .*= system.mask)
    radon!(sinogram, volume, system.angles; system.geometry, system.μ)
    fill!(patterns, 0)
    for (rows, slices) in system.layers
        @views patterns[:, :, rows] .= sinogram[:, :, slices] .* system.weights
    end
    return patterns
end

function _check_size(system, volume, patterns)
    size(volume) == _volume_size(system) || 
        throw(DimensionMismatch("the volume needs the size $(_volume_size(system)), but it is $(size(volume))"))
    size(patterns) == _pattern_size(system) || 
        throw(DimensionMismatch("the patterns need the size $(_pattern_size(system)), but it is $(size(patterns))"))
    return nothing
end
