"""
    iou(target, dose, threshold)

Intersection over union of the `target` and all voxels with a `dose` above the `threshold`. It is 1 for a perfect print.
"""
function iou(target, dose, threshold)
    threshold = Float32(threshold)
    intersection = _sum((t, d) -> Int(t > 0 && d > threshold), target, dose)
    union = _sum((t, d) -> Int(t > 0 || d > threshold), target, dose)
    return intersection / union
end

"""
    metrics(result)

A dictionary with the same numbers as `output_metrics.json` of Dr.TVAM:

* `efficiency`: the average of the patterns divided by their maximum. The projector should not be dark most of the time
* `iou`: the best [`iou`](@ref) of all thresholds between 0 and 1.3
* `best_threshold`: the threshold with the best `iou`
* `max_intensity_pattern`: the maximum of the patterns
* `best_threshold_normalized`: the threshold if the patterns are scaled to a maximum of 1
* `relative_time`: the inverse of it, i.e. proportional to the printing time with the same projector
"""
function metrics(result)
    (; patterns, dose, target) = result
    thresholds = range(0, 1.3, 100)
    ious = [iou(target, dose, t) for t in thresholds]
    best_iou, best = findmax(ious)
    max_intensity = Float64(maximum(patterns))
    normalized = thresholds[best] / max_intensity
    return Dict{String, Float64}(
        "efficiency" => sum(Float64, patterns) / length(patterns) / max_intensity,
        "iou" => best_iou,
        "best_threshold" => thresholds[best],
        "best_threshold_normalized" => normalized,
        "max_intensity_pattern" => max_intensity,
        "relative_time" => 1 / normalized,
    )
end

"""
    save_results(folder, result)

Save everything with the same names and array layouts as Dr.TVAM: `patterns.npz` and `patterns_normalized_uint8.npz` (with the key `patterns` and the size
`(n_patterns, resy, resx)`), `final.npy` (the dose) and `target.npy` with the size `(resz, resy, resx, 1)`, `loss.npy` and `output_metrics.json`.

See [`save_patterns`](@ref) for images.
"""
function save_results(folder, result)
    mkpath(folder)
    NPZ.npzwrite(joinpath(folder, "patterns.npz"), Dict("patterns" => _to_numpy(result.patterns)))
    NPZ.npzwrite(joinpath(folder, "patterns_normalized_uint8.npz"), Dict("patterns" => _to_numpy(_to_uint8(result.patterns))))
    to_volume(x) = (x = permutedims(x, (3, 2, 1)); reshape(x, size(x)..., 1))
    NPZ.npzwrite(joinpath(folder, "final.npy"), to_volume(result.dose))
    NPZ.npzwrite(joinpath(folder, "target.npy"), to_volume(Float32.(result.target)))
    NPZ.npzwrite(joinpath(folder, "loss.npy"), result.loss)
    open(io -> JSON.print(io, metrics(result), 4), joinpath(folder, "output_metrics.json"), "w")
    return folder
end

_to_numpy(patterns) = permutedims(patterns, (2, 3, 1))
_to_uint8(patterns) = (scale = 255 / max(maximum(patterns), floatmin(Float32)); floor.(UInt8, clamp.(patterns .* scale, 0, 255)))

"""
    save_patterns(folder, patterns)

Save the patterns as 8 bit images `0000.png`, `0001.png`, ... The brightest pixel of all patterns is 255.
"""
function save_patterns(folder, patterns)
    mkpath(folder)
    images = _to_uint8(patterns)
    digits = max(4, ndigits(size(images, 2) - 1))
    Threads.@threads for i in axes(images, 2)
        PNGFiles.save(joinpath(folder, string(i - 1; pad=digits) * ".png"), permutedims(images[:, i, :]))
    end
    return folder
end

"""
    load_patterns(file)

Load the patterns from a `patterns.npz` file of this package or of Dr.TVAM. The result has the size `(resx, n_patterns, resy)`.
"""
load_patterns(file) = permutedims(Float32.(NPZ.npzread(file)["patterns"]), (3, 1, 2))
