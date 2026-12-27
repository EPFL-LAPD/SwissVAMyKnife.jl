# `map!` and `sum` without temporary arrays. CPU arrays are processed with several threads.

function _chunks(n)
    k = min(Threads.nthreads(), max(1, n ÷ 2^14))
    return [(1 + (i - 1) * n ÷ k):(i * n ÷ k) for i in 1:k]
end

function _map!(f::F, dest::AbstractArray, arrays...) where F
    dest .= f.(arrays...)
    return dest
end

function _map!(f::F, dest::Array, arrays::Array...) where F
    all(a -> size(a) == size(dest), arrays) || throw(DimensionMismatch("arrays need the same size"))
    Threads.@threads for r in _chunks(length(dest))
        @inbounds @simd for i in r
            dest[i] = f(map(a -> a[i], arrays)...)
        end
    end
    return dest
end

_sum(f::F, arrays...) where F = Float64(sum(Broadcast.instantiate(Broadcast.broadcasted(f, arrays...))))

function _sum(f::F, arrays::Array...) where F
    n = length(first(arrays))
    all(a -> length(a) == n, arrays) || throw(DimensionMismatch("arrays need the same size"))
    chunks = _chunks(n)
    sums = zeros(Float64, length(chunks))
    Threads.@threads for c in eachindex(chunks)
        s = 0.0
        @inbounds @simd for i in chunks[c]
            s += f(map(a -> a[i], arrays)...)
        end
        sums[c] = s
    end
    return sum(sums)
end
