# Light in the vial

Each pixel of the projector is one ray. All rays of a pattern are parallel and perpendicular to the axis of the vial. Therefore, a ray always stays in the same slice,
and it is enough to look at the vial from the top.

## Refraction
```@raw html
<img src="../assets/drawing_angle.png" alt="drawing of the angular geometry" width="500"/>
```

A ray hits the vial with the distance $y$ to the axis. The angles at the outer surface with the radius $R_o$ and at the inner surface with the radius $R_i$ follow from Snell's law:

$$\sin\alpha = \frac{y}{R_o}, \quad \sin\beta = \frac{\sin\alpha}{n_\text{vial}}, \quad \sin\beta' = \frac{R_o}{R_i} \sin\beta, \quad \sin\gamma = \frac{n_\text{vial}}{n_\text{resin}} \sin\beta'.$$

This gives the distance of the ray to the axis within the resin, and the total deflection:

$$y' = R_i \sin\gamma = \frac{y}{n_\text{resin}}, \quad \delta_\text{ges} = (\alpha - \beta) + (\beta' - \gamma).$$

``y'`` does not depend on the vial, because $n \cdot \text{distance}$ is constant in a rotationally symmetric system. If the surrounding is not air, all refractive indices are divided by its refractive index.

Both numbers define a straight line through the resin, which [RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl) traces through the voxels. A ray is lost if it misses the vial, if it only passes the wall, or if there is a total 
internal reflection.

How much of the resin is reachable? With $|y| < R_o$ it is only the region with a radius of $R_o / n_\text{resin}$. An object with a larger radius can not be printed without an index matching bath.

```@example physics
using SwissVAMyKnife, Plots

vial = CylindricalVial(r_int=7.6, r_ext=8.3, ior=1.58, medium=Medium(ior=1.4849, extinction=0.054))
circle(r) = (r .* cos.(0:0.01:2π+0.01), r .* sin.(0:0.01:2π+0.01))
p = plot(circle(vial.r_ext); aspect_ratio=:equal, color=:gray, label=nothing, axis=false, grid=false, size=(450, 450))
plot!(p, circle(vial.r_int); color=:gray, label=nothing)
for y in range(-8.2, 8.2, 21)
    p_axis, δ, T = SwissVAMyKnife.refract(vial, y)
    T == 0 && continue
    s = [-1, 1] .* sqrt(vial.r_int^2 - p_axis^2)
    # points in the resin: entry and exit
    x = s .* cos(δ) .+ p_axis * sin(δ)
    h = p_axis * cos(δ) .- s .* sin(δ)
    plot!(p, [-10; -sqrt(vial.r_ext^2 - y^2); x], [y; y; h]; color=:red, alpha=T, label=nothing)
end
p
```

## Reflection
At both surfaces a part of the light is reflected. The Fresnel equations for unpolarized light give the reflectance

$$R = \frac{1}{2}\left(\frac{n_1 \cos\theta_1 - n_2\cos\theta_2}{n_1 \cos\theta_1 + n_2\cos\theta_2}\right)^2 + \frac{1}{2}\left(\frac{n_2 \cos\theta_1 - n_1\cos\theta_2}{n_2 \cos\theta_1 + n_1\cos\theta_2}\right)^2$$

and the ray keeps the fraction $T = (1 - R_\text{outside}) (1 - R_\text{inside})$. The reflected light is not simulated.

## Absorption
In the resin, the energy of a ray decreases with $\exp(-\mu s)$ where $s$ is the distance to the inner surface of the vial. A voxel between $s_1$ and $s_2$ absorbs

$$E = P \cdot \Delta^2 \cdot t \cdot T \cdot \left(e^{-\mu s_1} - e^{-\mu s_2}\right)$$

with the pattern $P$ (power per area), the pixel size $\Delta$ and the printing time $t$. The dose is the sum of $E$ over all rays, divided by the volume of the voxel. 

So patterns in mW/mm² and a time in s give a dose in mJ/mm³. For the optimization the units are arbitrary, and the dose at the end is normalized such that 1 is the upper limit.
