"""
    Medium(; ior=1, extinction=0, albedo=0)

The resin with the refractive index `ior` and the absorption coefficient `extinction` in 1/mm. Scattering is not supported, so
`albedo` has to be 0.
"""
Base.@kwdef struct Medium
    ior::Float64 = 1.0
    extinction::Float64 = 0.0
    albedo::Float64 = 0.0

    function Medium(ior, extinction, albedo)
        ior ≥ 1 || throw(ArgumentError("the refractive index `ior` has to be at least 1, but is $ior"))
        extinction ≥ 0 || throw(ArgumentError("`extinction` has to be positive, but is $extinction"))
        albedo == 0 || throw(ArgumentError("scattering is not supported, `albedo` has to be 0. Use Dr.TVAM instead"))
        return new(ior, extinction, albedo)
    end
end

abstract type Vial end

"""
    IndexMatchedVial(; r, medium, height=40)

A cylinder of resin with the radius `r` in mm, within a bath with the same refractive index. All rays are straight.
JSON: `"type": "index_matched"`.
"""
Base.@kwdef struct IndexMatchedVial <: Vial
    r::Float64
    medium::Medium
    height::Float64 = 40.0

    function IndexMatchedVial(r, medium, height)
        r > 0 && height > 0 || throw(ArgumentError("the radius `r` and the `height` of the vial have to be positive"))
        return new(r, medium, height)
    end
end

"""
    CylindricalVial(; r_int, r_ext, ior, medium, ior_surrounding=1, height=40)

A round vial with the inner radius `r_int` and the outer radius `r_ext` in mm. The rays are refracted at both surfaces, and a part of the light is 
reflected (Fresnel equations, unpolarized light). JSON: `"type": "cylindrical"`.
"""
Base.@kwdef struct CylindricalVial <: Vial
    r_int::Float64
    r_ext::Float64
    ior::Float64
    medium::Medium
    ior_surrounding::Float64 = 1.0
    height::Float64 = 40.0

    function CylindricalVial(r_int, r_ext, ior, medium, ior_surrounding, height)
        0 < r_int < r_ext || throw(ArgumentError("the vial needs `0 < r_int < r_ext`, but r_int=$r_int and r_ext=$r_ext"))
        ior ≥ 1 && ior_surrounding ≥ 1 || throw(ArgumentError("the refractive indices have to be at least 1"))
        height > 0 || throw(ArgumentError("the `height` of the vial has to be positive"))
        return new(r_int, r_ext, ior, medium, ior_surrounding, height)
    end
end

radius(vial::IndexMatchedVial) = vial.r
radius(vial::CylindricalVial) = vial.r_int

"""
    CollimatedProjector(; n_patterns, resx, resy, pixel_size, clockwise=false, distance=20)

A projector with `resx × resy` pixels of the size `pixel_size` in mm, measured at the vial. All rays are parallel. It moves around the vial, and
shows `n_patterns` patterns which are equally distributed over 360°. `distance` has no influence. JSON: `"type": "collimated"`.
"""
Base.@kwdef struct CollimatedProjector
    n_patterns::Int
    resx::Int
    resy::Int
    pixel_size::Float64
    clockwise::Bool = false
    distance::Float64 = 20.0

    function CollimatedProjector(n_patterns, resx, resy, pixel_size, clockwise, distance)
        n_patterns > 0 && resx > 0 && resy > 0 && pixel_size > 0 || 
            throw(ArgumentError("`n_patterns`, `resx`, `resy` and `pixel_size` of the projector have to be positive"))
        return new(n_patterns, resx, resy, pixel_size, clockwise, distance)
    end
end

"""
    Sensor(; scalex, scaley, scalez, resx, resy, resz)

The simulated volume. It is centered at the rotational axis and has a size of `scalex × scaley × scalez` in mm and `resx × resy × resz` voxels.
In JSON, the resolution is in `"film"`, as for Dr.TVAM. The voxels need to have the same size in x and y.
"""
Base.@kwdef struct Sensor
    scalex::Float64
    scaley::Float64
    scalez::Float64
    resx::Int
    resy::Int
    resz::Int

    function Sensor(scalex, scaley, scalez, resx, resy, resz)
        min(scalex, scaley, scalez) > 0 && min(resx, resy, resz) > 0 || 
            throw(ArgumentError("the size and the resolution of the sensor have to be positive"))
        dx, dy = scalex / resx, scaley / resy
        isapprox(dx, dy; rtol=1e-4) || 
            throw(ArgumentError("the voxels of the sensor need the same size in x and y, but `scalex / resx` = $dx and `scaley / resy` = $dy"))
        return new(scalex, scaley, scalez, resx, resy, resz)
    end
end

Base.size(sensor::Sensor) = (sensor.resx, sensor.resy, sensor.resz)
voxel_size(sensor::Sensor) = (sensor.scalex / sensor.resx, sensor.scaley / sensor.resy, sensor.scalez / sensor.resz)

"""
    Target(; filename, size=1, box_center_x=0, box_center_y=0, box_center_z=0, scale_and_center=true)

The mesh which should be printed, a `.ply`, `.stl` or `.obj` file. It is scaled such that the longest side of its bounding box is `size` in mm, and the center of the 
bounding box is moved to `(box_center_x, box_center_y, box_center_z)`. With `scale_and_center=false` the coordinates of the file are used in mm.
"""
Base.@kwdef struct Target
    filename::String
    size::Float64 = 1.0
    box_center_x::Float64 = 0.0
    box_center_y::Float64 = 0.0
    box_center_z::Float64 = 0.0
    scale_and_center::Bool = true
end

abstract type Loss end

function _reduction(reduction)
    reduction in ("sum", "mean") || throw(ArgumentError("`reduction` has to be \"sum\" or \"mean\", but is \"$reduction\""))
    return reduction
end

"""
    ThresholdLoss(; tl=0.9, tu=0.95, K=2, weight_object=1, weight_void=1, weight_limit=1, weight_sparsity=0, M=4, reduction="sum")

The dose of the object should be between `tu` and 1, and everywhere else below `tl`. With `relu(x) = max(x, 0)`, the loss is the sum over 
* `weight_object * relu(tu - dose)^K + weight_limit * relu(dose - 1)^K` for the voxels of the object,
* `weight_void * relu(dose - tl)^K` for all other voxels,
* `weight_sparsity * pattern^M` for the pixels of the patterns. A higher weight avoids single bright pixels.

JSON: `"type": "threshold"`.
"""
Base.@kwdef struct ThresholdLoss <: Loss
    tl::Float64 = 0.9
    tu::Float64 = 0.95
    K::Float64 = 2
    weight_object::Float64 = 1
    weight_void::Float64 = 1
    weight_limit::Float64 = 1
    weight_sparsity::Float64 = 0
    M::Float64 = 4
    reduction::String = "sum"

    function ThresholdLoss(tl, tu, K, weight_object, weight_void, weight_limit, weight_sparsity, M, reduction)
        0 ≤ tl < tu || throw(ArgumentError("the loss needs `0 ≤ tl < tu`, but tl=$tl and tu=$tu"))
        K ≥ 1 && M ≥ 1 || throw(ArgumentError("the exponents `K` and `M` have to be at least 1"))
        return new(tl, tu, K, weight_object, weight_void, weight_limit, weight_sparsity, M, _reduction(reduction))
    end
end

"""
    L2Loss(; reduction="sum")

The sum of `(dose - target)^2`. JSON: `"type": "l2"`.
"""
Base.@kwdef struct L2Loss <: Loss
    reduction::String = "sum"
    L2Loss(reduction) = new(_reduction(reduction))
end

"""
    LBFGS(; m=5, search_it=20)

L-BFGS with a memory of `m` steps, and up to `search_it` reductions of the step size. The dose is linear in the patterns, therefore the line search does 
not need further simulations. JSON: `"type": "lbfgs"`.
"""
Base.@kwdef struct LBFGS
    m::Int = 5
    search_it::Int = 20

    function LBFGS(m, search_it)
        m > 0 && search_it > 0 || throw(ArgumentError("`m` and `search_it` have to be positive"))
        return new(m, search_it)
    end
end

"""
    OSMO()

Object-space model optimization, see [Rackson et al. 2021](https://doi.org/10.1016/j.addma.2021.102367). It uses `tl` and `tu` of the [`ThresholdLoss`](@ref), and the maximum of
the dose is always 1. It is only included for comparisons, [`LBFGS`](@ref) gives better results. JSON: `"type": "osmo"`.
"""
struct OSMO end

"""
    PrintConfig(; vial, projector, sensor, target, loss=ThresholdLoss(), optimizer=LBFGS(), n_steps=40, time=1, output=nothing)

All settings of a print, see [`load_config`](@ref) for the same as JSON file. All lengths are in mm.

`target` is a [`Target`](@ref) or an array with the size of the sensor, where values larger than 0 are the object. `n_steps` is the number of steps of
the optimizer, `time` the duration of the print, and `output` the folder for the results.
"""
Base.@kwdef struct PrintConfig{V <: Vial, T, L <: Loss, O <: Union{LBFGS, OSMO}}
    vial::V
    projector::CollimatedProjector
    sensor::Sensor
    target::T
    loss::L = ThresholdLoss()
    optimizer::O = LBFGS()
    n_steps::Int = 40
    time::Float64 = 1.0
    output::Union{Nothing, String} = nothing

    function PrintConfig(vial::V, projector, sensor, target::T, loss::L, optimizer::O, n_steps, time, output) where {V, T, L, O}
        _check_target(target, sensor)
        n_steps > 0 && time > 0 || throw(ArgumentError("`n_steps` and `time` have to be positive"))
        sensor.scalez ≤ vial.height || 
            throw(ArgumentError("the sensor is higher (`scalez` = $(sensor.scalez) mm) than the vial (`height` = $(vial.height) mm)"))
        return new{V, T, L, O}(vial, projector, sensor, target, loss, optimizer, n_steps, time, output)
    end
end

function _check_target(target, sensor)
    target isa Union{Target, AbstractArray{<:Any, 3}} || throw(ArgumentError("`target` has to be a `Target` or a 3D array"))
    target isa AbstractArray && size(target) != size(sensor) && 
        throw(DimensionMismatch("the target has the size $(size(target)), but the sensor $(size(sensor))"))
    return nothing
end


# JSON

const VIALS = Dict("index_matched" => IndexMatchedVial, "cylindrical" => CylindricalVial)
const LOSSES = Dict("threshold" => ThresholdLoss, "l2" => L2Loss)

# Settings of Dr.TVAM without influence for one regular ray per pixel
const IGNORED = ("spp", "spp_ref", "spp_grad", "spp_filter_radon", "max_depth", "rr_depth", "max_depth_ref", "rr_depth_ref", "progressive", 
                 "regular_sampling", "transmission_only", "filter_radon", "filter_corner", "export_wasserstein_distance")

_error_key(name, key, reason) = throw(ArgumentError("config: `$name.$key` $reason"))

# construct T with the entries of the dictionary
function _parse(::Type{T}, dict, name; ignore=()) where T
    dict isa AbstractDict || throw(ArgumentError("config: `$name` has to be a JSON object like {...}"))
    keywords = Pair{Symbol, Any}[]
    for (key, value) in dict
        key in ignore && continue
        hasfield(T, Symbol(key)) || _error_key(name, key, "is not supported. Possible are: $(join(fieldnames(T), ", "))")
        type = fieldtype(T, Symbol(key))
        push!(keywords, Symbol(key) => type == Medium ? _parse(Medium, value, "$name.$key"; ignore=("phase",)) : value)
    end
    try
        return T(; keywords...)
    catch err
        err isa UndefKeywordError && _error_key(name, err.var, "is missing")
        err isa Union{MethodError, InexactError} && throw(ArgumentError("config: `$name` contains a value with a wrong type: $(dict)"))
        rethrow()
    end
end

function _type(dict, name, types)
    type = get(dict, "type", nothing)
    haskey(types, type) || _error_key(name, "type", "is \"$type\", but supported are only: $(join(sort(collect(keys(types))), ", "))")
    return types[type]
end

function _parse_config(dict, folder)
    for key in ("vial", "projector", "sensor", "target")
        haskey(dict, key) || throw(ArgumentError("config: `$key` is missing"))
    end
    for key in keys(dict)
        key in IGNORED || hasfield(PrintConfig, Symbol(key)) || 
            throw(ArgumentError("config: `$key` is not supported. Use Dr.TVAM for this"))
    end
    get(dict, "transmission_only", true) || @warn "config: reflected rays are not simulated, `transmission_only` is always true"
    haskey(dict, "filter_corner") && @warn "config: `filter_corner` is not supported and ignored"
    if !get(dict, "regular_sampling", get(dict, "spp", 1) == 1)
        @info "One ray through the center of each pixel is used, as with `\"regular_sampling\": true` and `\"spp\": 1`"
    end

    vial = _parse(_type(dict["vial"], "vial", VIALS), dict["vial"], "vial"; ignore=("type",))

    _type(dict["projector"], "projector", Dict("collimated" => CollimatedProjector))
    motion = get(dict["projector"], "motion", "circular")
    motion == "circular" || _error_key("projector", "motion", "has to be \"circular\"")
    projector = _parse(CollimatedProjector, dict["projector"], "projector"; ignore=("type", "motion"))

    film = get(dict["sensor"], "film", Dict{String, Any}())
    get(film, "surface_aware", false) && _error_key("sensor.film", "surface_aware", "is not supported")
    # the defaults of Dr.TVAM
    sensor_dict = merge(Dict{String, Any}("scalex" => 1, "scaley" => 1, "scalez" => 1, "resx" => 256, "resy" => 256, "resz" => 256), film, dict["sensor"])
    sensor = _parse(Sensor, sensor_dict, "sensor"; ignore=("type", "film", "surface_aware"))

    target = dict["target"]
    if target isa AbstractDict
        target = _parse(Target, target, "target")
        target = Target(_find_file(target.filename, folder), (getfield(target, i) for i in 2:nfields(target))...)
    end

    loss_dict = get(dict, "loss", Dict("type" => "threshold"))
    # Dr.TVAM accepts the sparsity for "l2", but does not use it
    loss = _parse(_type(loss_dict, "loss", LOSSES), loss_dict, "loss"; ignore=("type", (loss_dict["type"] == "l2" ? ("M", "weight_sparsity") : ())...))

    optimizer_dict = get(dict, "optimizer", Dict("type" => "lbfgs"))
    optimizer = _parse(_type(optimizer_dict, "optimizer", Dict("lbfgs" => LBFGS, "osmo" => OSMO)), optimizer_dict, "optimizer"; ignore=("type",))

    others = [Symbol(key) => dict[key] for key in ("n_steps", "time", "output") if haskey(dict, key)]
    return PrintConfig(; vial, projector, sensor, target, loss, optimizer, others...)
end

# relative to the config file, or to the current folder
function _find_file(filename, folder)
    for file in (joinpath(folder, filename), abspath(filename))
        isfile(file) && return file
    end
    throw(ArgumentError("config: the target `$filename` was not found in $folder"))
end

_to_dict(x::AbstractDict) = Dict{String, Any}(string(k) => _to_dict(v) for (k, v) in x)
_to_dict(x) = x

function _override!(dict, key, value)
    path = split(string(key), '.')
    for k in path[1:end-1]
        dict = get!(dict, k, Dict{String, Any}())
    end
    dict[path[end]] = value
    return dict
end

"""
    load_config(file, overrides...)
    load_config(dict, overrides...; folder=pwd())

Load the settings from a JSON file, or from a dictionary with the same structure. The format is the one of Dr.TVAM, but not everything is supported.
Settings which would change the result but are not supported throw an error.

`overrides` replace single entries, nested keys are separated by dots:
```julia
config = load_config("config.json", "n_steps" => 10, "loss.tl" => 0.7)
```

# Example
```json
{
    "vial": {
        "type": "cylindrical", "r_int": 7.6, "r_ext": 8.3, "ior": 1.58,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    },
    "projector": {"type": "collimated", "n_patterns": 300, "resx": 400, "resy": 200, "pixel_size": 0.02},
    "sensor": {"scalex": 4, "scaley": 4, "scalez": 4, "film": {"resx": 200, "resy": 200, "resz": 200}},
    "target": {"filename": "object.stl", "size": 3},
    "loss": {"type": "threshold", "tl": 0.8, "tu": 0.95},
    "n_steps": 30
}
```
"""
function load_config(dict::AbstractDict, overrides::Pair...; folder=pwd())
    dict = _to_dict(dict)
    foreach(((key, value),) -> _override!(dict, key, value), overrides)
    return _parse_config(dict, folder)
end

function load_config(file::AbstractString, overrides::Pair...)
    isfile(file) || throw(ArgumentError("the config `$file` does not exist"))
    return load_config(JSON.parsefile(file), overrides...; folder=dirname(abspath(file)))
end
