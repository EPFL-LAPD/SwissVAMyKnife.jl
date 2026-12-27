"""
    refract(vial, y)

Follow a ray which moves in x-direction, and which has the distance `y` to the rotational axis before it enters the `vial`.

Returns `(p, δ, T)`: within the resin the ray has the (signed) distance `p` to the rotational axis, `δ` is the angle by which it is deflected towards the axis, and `T` is
the fraction of the light which is transmitted through all surfaces. `T = 0` if the ray does not reach the resin.
"""
refract(vial::IndexMatchedVial, y) = (y, zero(y), abs(y) < vial.r ? one(y) : zero(y))

function refract(vial::CylindricalVial, y)
    (; r_int, r_ext, ior, ior_surrounding) = vial
    ior_resin = vial.medium.ior
    lost = (y * ior_surrounding / ior_resin, zero(y), zero(y))
    abs(y) < r_ext || return lost

    # `ior * distance to the axis` is constant for all surfaces, because of Snell's law and the rotational symmetry 
    p_vial = y * ior_surrounding / ior
    p = y * ior_surrounding / ior_resin
    # the ray only passes the glass, or there is a total internal reflection
    abs(p_vial) < min(r_int, r_ext) && abs(p) < r_int || return lost

    # sines of the angles at the outer and inner surface 
    out₁, out₂ = y / r_ext, p_vial / r_ext
    in₁, in₂ = p_vial / r_int, p / r_int
    δ = asin(out₁) - asin(out₂) + asin(in₁) - asin(in₂)
    T = (1 - fresnel_reflection(ior_surrounding, ior, out₁, out₂)) * (1 - fresnel_reflection(ior, ior_resin, in₁, in₂))
    return p, δ, T
end

"""
    fresnel_reflection(n₁, n₂, sin₁, sin₂)

Reflected fraction of unpolarized light at a surface between the refractive indices `n₁` and `n₂`, for the sines of both angles.
"""
function fresnel_reflection(n₁, n₂, sin₁, sin₂)
    cos₁, cos₂ = sqrt(1 - sin₁^2), sqrt(1 - sin₂^2)
    r_s = (n₁ * cos₁ - n₂ * cos₂) / (n₁ * cos₁ + n₂ * cos₂)
    r_p = (n₂ * cos₁ - n₁ * cos₂) / (n₂ * cos₁ + n₁ * cos₂)
    return (r_s^2 + r_p^2) / 2
end

# Positions `(s₁, s₂)` along the ray `s * direction + p * normal` where it enters and leaves the rectangle. `s₁ > s₂` if it misses it.
function _enter_leave(direction, normal, p, half_size)
    s₁, s₂ = -Inf, Inf
    for (d, n, h) in zip(direction, normal, half_size)
        if abs(d) > 1e-12
            a, b = minmax((-h - p * n) / d, (h - p * n) / d)
            s₁, s₂ = max(s₁, a), min(s₂, b)
        elseif abs(p * n) > h
            return Inf, -Inf
        end
    end
    return s₁, s₂
end
