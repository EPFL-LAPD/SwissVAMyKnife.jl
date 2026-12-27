_relu(x) = max(x, zero(x))
# much faster than `x^2f0` for the standard case
_power(x, K) = K == 2 ? x * x : x^K

# Functions `(dose, is_object) -> loss` and its derivative. `scale` is only different from 1 for `reduction="mean"`
function _voxel_loss(loss::ThresholdLoss, scale)
    tl, tu, K = Float32(loss.tl), Float32(loss.tu), Float32(loss.K)
    w_object, w_void, w_limit = Float32.(scale .* (loss.weight_object, loss.weight_void, loss.weight_limit))
    return (x, object) -> object ? w_object * _power(_relu(tu - x), K) + w_limit * _power(_relu(x - 1), K) : w_void * _power(_relu(x - tl), K)
end

function _voxel_gradient(loss::ThresholdLoss, scale)
    tl, tu, K = Float32(loss.tl), Float32(loss.tu), Float32(loss.K)
    w_object, w_void, w_limit = Float32.(scale .* K .* (loss.weight_object, loss.weight_void, loss.weight_limit))
    slope(x) = x > 0 ? _power_gradient(x, K) : zero(x)
    return (x, object) -> object ? w_limit * slope(x - 1) - w_object * slope(tu - x) : w_void * slope(x - tl)
end
_power_gradient(x, K) = K == 2 ? x : x^(K - 1)

function _voxel_loss(::L2Loss, scale)
    w = Float32(scale)
    return (x, object) -> w * (x - object)^2
end

function _voxel_gradient(::L2Loss, scale)
    w = Float32(2 * scale)
    return (x, object) -> w * (x - object)
end

_scale(loss, n) = loss.reduction == "mean" ? 1 / n : 1.0

_sparsity(::L2Loss) = 0.0
_sparsity(loss::ThresholdLoss) = loss.weight_sparsity

function _pattern_loss(loss, patterns, n)
    _sparsity(loss) == 0 && return 0.0
    w, M = Float32(_sparsity(loss) * _scale(loss, n)), Float32(loss.M)
    return _sum(p -> w * abs(p)^M, patterns)
end

function _add_pattern_gradient!(gradient, loss, patterns, n)
    _sparsity(loss) == 0 && return gradient
    w, M = Float32(_sparsity(loss) * _scale(loss, n) * loss.M), Float32(loss.M)
    return _map!((g, p) -> g + w * sign(p) * abs(p)^(M - 1), gradient, gradient, patterns)
end
