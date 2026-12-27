const USAGE = """
Optimize the patterns for tomographic volumetric printing.

    julia -m SwissVAMyKnife config.json [-D key=value]... [--backend cuda|cpu] [--patterns file.npz]

    -D key=value       replace a value of the config, nested keys are separated by dots
    --backend          "cuda" requires that CUDA.jl is installed. The default is "cpu"
    --patterns         only simulate the dose of these patterns

The results are saved in the folder `output` of the config, by default the folder of the config.
"""

function main(args)
    file, backend, patterns = nothing, "cpu", nothing
    overrides = Pair{String, Any}[]
    args = collect(String, args)
    next_value(option) = isempty(args) ? throw(ArgumentError("$option needs a value")) : popfirst!(args)
    while !isempty(args)
        arg = popfirst!(args)
        if arg in ("-h", "--help")
            print(USAGE)
            return 0
        elseif arg == "-D"
            override = split(next_value(arg), '='; limit=2)
            length(override) == 2 || throw(ArgumentError("-D needs the format key=value"))
            push!(overrides, String(override[1]) => _parse_value(override[2]))
        elseif arg == "--backend"
            backend = next_value(arg)
        elseif arg == "--patterns"
            patterns = next_value(arg)
        elseif startswith(arg, "-") || !isnothing(file)
            throw(ArgumentError("unknown argument $arg\n\n$USAGE"))
        else
            file = arg
        end
    end
    if isnothing(file)
        print(USAGE)
        return 1
    end

    config = load_config(file, overrides...)
    if isnothing(config.output)
        config = load_config(file, overrides..., "output" => dirname(abspath(file)))
    end
    # the call is compiled after CUDA was loaded
    result = Base.invokelatest(_run, config, _backend(backend), patterns)
    show(stdout, MIME"text/plain"(), result)
    println("\n  saved in:   ", config.output)
    return 0
end

function _run(config, backend, file)
    isnothing(file) && return optimize(config; backend)
    patterns = load_patterns(file)
    target = voxelize(config.target, config.sensor)
    seconds = @elapsed dose = simulate(config, patterns; backend)
    loss = [_sum(_voxel_loss(config.loss, _scale(config.loss, length(dose))), dose, target)]
    result = PrintResult(patterns, dose, target, loss, seconds, config)
    save_results(config.output, result)
    return result
end

function _backend(name)
    name == "cpu" && return Array
    name == "cuda" || throw(ArgumentError("the backend has to be \"cuda\" or \"cpu\", but is \"$name\""))
    CUDA = Base.require(Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"))
    return Base.invokelatest(getproperty, CUDA, :CuArray)
end

function _parse_value(string)
    for T in (Int, Float64, Bool)
        value = tryparse(T, string)
        isnothing(value) || return value
    end
    return String(string)
end

@static if VERSION ≥ v"1.11"
    @main
end
