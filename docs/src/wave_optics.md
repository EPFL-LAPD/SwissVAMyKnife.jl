# Wave optics

If the features of a print are only a few µm wide, diffraction matters. For this case there is a model for coherent light, which was published in 
[Wechsler et al. 2024](https://doi.org/10.1364/OE.521322).

It is defined in Julia with a [`WavePrintConfig`](@ref) instead of a config file. Everything else is the same as for rays:

```@example wave
using SwissVAMyKnife, Plots

# 20 µm × 20 µm × 10 µm, with a tube as target
sensor = Sensor(scalex=0.02, scaley=0.02, scalez=0.01, resx=64, resy=64, resz=32)
x = range(-1, 1, 64)
target = [0.3 < hypot(x, y) < 0.7 && abs(z) < 0.6 for x in x, y in x, z in range(-1, 1, 32)]

config = WavePrintConfig(; sensor, target, wavelength=405e-6 / 1.5, angles=range(0, π, 41)[1:40], n_steps=15)
result = optimize(config; verbose=false)
```

```@example wave
gray(x; kwargs...) = heatmap(x; aspect_ratio=:equal, color=:grays, axis=false, grid=false, kwargs...)
plot(gray(result.patterns[:, 1, :]'; yflip=true, title="amplitude"), gray(result.dose[:, :, 16]'; title="dose"); size=(800, 330))
```

Use `optimize(config; backend=CuArray)` for a GPU. The [notebook](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/blob/main/examples/3_wave_optics.jl) prints a 3D Benchy of 100 µm with 180³ voxels.

## Model
The light of a pattern is a coherent wave with a flat phase in the plane of the axis, and the pattern $P$ is its amplitude. The angular spectrum method propagates it to the distance $s$:

$$E(s) = \mathcal{F}^{-1}\left[\mathcal{F}[P] \cdot W \cdot \exp\left(2 \pi i \, s \, \sqrt{1/\lambda^2 - f_x^2 - f_z^2}\right)\right]$$

with the wavelength $\lambda$ within the resin. The arrays are padded with zeros to the double size, and $W$ is the [band limit](https://doi.org/10.1364/OE.17.019662) which avoids aliasing, with a smooth edge. 
Different angles are not coherent with each other, therefore the dose is the average intensity of all angles:

$$D = \frac{1}{N} \sum_{i=1}^{N} \mathcal{R}_{\alpha_i} |E_i|^2$$

where the operator $\mathcal{R}_\alpha$ rotates the volume with a bilinear interpolation.

* The intensity in front of the axis and behind it is the same, so angles between 0 and π are enough.
* Refraction, reflection and absorption are not included. 
* Large volumes are slow, because each pattern requires many Fourier transforms. The memory is small because only a few depths are calculated at the same time, 
  see `max_memory` of [`WaveSystem`](@ref).

## Differences to version 0.2
The simulation gives the same dose and gradients as the version of the publication, this is part of the tests. The layout of the arrays is now the same as for rays: `patterns` has the 
size `(resx, n_patterns, resz)`.

The 3D Benchy of the notebook with 180³ voxels, 199 patterns and 30 steps on an RTX 3060:

| | Version 0.3 | Version 0.2 |
|---|---|---|
| time | 120 s | 1150 s |
| reserved GPU memory | 0.8 GB | 10 GB (limit) |
| IoU | 1.0 | 1.0 |
| lowest dose in the object | 0.73 | 0.73 |
| highest dose outside | 0.67 | 0.67 |

If `depth` is not set, the voxels have the same distance along the light and perpendicular to it. `depth=sensor.scalex` gives the slightly larger distance of the old examples.
For an even number of voxels, the axis is now exactly in the center of the volume and not half a voxel away from it.

The [original notebooks](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/tree/main/legacy) for version 0.2 still work, with all packages in the versions of that time.
