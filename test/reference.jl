# Slow but simple reference with Float64: each ray is traced through the vial with Snell's law in vector form, and through all voxels
module Reference

using LinearAlgebra
using SwissVAMyKnife

# next intersection with a circle around the origin
function hit(origin, direction, r)
    b = dot(origin, direction)
    d = b^2 - dot(origin, origin) + r^2
    d ≤ 0 && return nothing
    for t in (-b - sqrt(d), -b + sqrt(d))
        t > 1e-9 && return t
    end
    return nothing
end

# new direction and transmission at a surface with the refractive indices n₁ and n₂
function refract(direction, normal, n₁, n₂)
    cos₁ = -dot(direction, normal)
    sin²₂ = (n₁ / n₂)^2 * (1 - cos₁^2)
    sin²₂ ≥ 1 && return direction, 0.0
    cos₂ = sqrt(1 - sin²₂)
    r_s = (n₁ * cos₁ - n₂ * cos₂) / (n₁ * cos₁ + n₂ * cos₂)
    r_p = (n₂ * cos₁ - n₁ * cos₂) / (n₂ * cos₁ + n₁ * cos₂)
    return n₁ / n₂ .* direction .+ (n₁ / n₂ * cos₁ - cos₂) .* normal, 1 - (r_s^2 + r_p^2) / 2
end

# origin and direction within the resin, the length until the ray leaves it, and the intensity
function enter(vial::IndexMatchedVial, origin, direction)
    t = hit(origin, direction, vial.r)
    isnothing(t) && return nothing
    origin = origin .+ t .* direction
    return origin, direction, -2 * dot(origin, direction), 1.0
end

function enter(vial::CylindricalVial, origin, direction)
    T = 1.0
    for (r, n₁, n₂) in ((vial.r_ext, vial.ior_surrounding, vial.ior), (vial.r_int, vial.ior, vial.medium.ior))
        t = hit(origin, direction, r)
        isnothing(t) && return nothing
        # the outer surface is hit from inside, so the ray does not reach the resin
        origin = origin .+ t .* direction
        dot(origin, direction) < 0 || return nothing
        direction, T_surface = refract(direction, origin ./ r, n₁, n₂)
        T_surface == 0 && return nothing
        T *= T_surface
    end
    return origin, direction, -2 * dot(origin, direction), T
end

function simulate(config, patterns)
    (; vial, projector, sensor) = config
    σ = vial.medium.extinction
    N = size(sensor)
    d = (sensor.scalex, sensor.scaley, sensor.scalez) ./ N
    dose = zeros(N)
    for row in axes(patterns, 3), a in axes(patterns, 2), column in axes(patterns, 1)
        energy = patterns[column, a, row] * projector.pixel_size^2 * config.time
        energy == 0 && continue
        z = (projector.resy / 2 - (row - 0.5)) * projector.pixel_size
        iz = floor(Int, z / d[3] + N[3] / 2 + 1e-6) + 1
        1 ≤ iz ≤ N[3] || continue
        α = (projector.clockwise ? -1 : 1) * 2π * (a - 1) / projector.n_patterns
        y = (column - 0.5 - projector.resx / 2) * projector.pixel_size
        ray = enter(vial, 100 .* [cos(α), sin(α)] .+ y .* [-sin(α), cos(α)], [-cos(α), -sin(α)])
        isnothing(ray) && continue
        origin, direction, len, T = ray
        # all intersections with the grid
        t = [0.0, len]
        for k in 1:2, i in 0:N[k]
            s = ((i - N[k] / 2) * d[k] - origin[k]) / direction[k]
            0 < s < len && push!(t, s)
        end
        sort!(t)
        for (t₁, t₂) in zip(t[1:end-1], t[2:end])
            center = origin .+ (t₁ + t₂) / 2 .* direction
            ix, iy = floor(Int, center[1] / d[1] + N[1] / 2) + 1, floor(Int, center[2] / d[2] + N[2] / 2) + 1
            1 ≤ ix ≤ N[1] && 1 ≤ iy ≤ N[2] || continue
            dose[ix, iy, iz] += energy * T * exp(-σ * t₁) * -expm1(-σ * (t₂ - t₁)) / prod(d)
        end
    end
    return dose
end

end
