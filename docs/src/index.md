# SwissVAMyKnife.jl

[Tomographic Volumetric Additive Manufacturing](https://www.nature.com/articles/s41467-020-14630-4) (TVAM) is a 3D printing technique. 
A projector illuminates a rotating vial with a photosensitive resin. Once a voxel received enough light, it polymerizes.

This package calculates the patterns for the projector, such that only the object polymerizes.

![Benchy](assets/benchy.png)

* **Fast**: 5-16 times faster than Dr.TVAM on the same GPU, see [Comparison with Dr.TVAM](comparison.md)
* **The same config files** as [Dr.TVAM](https://github.com/rgl-epfl/drtvam), and the same output files
* Refraction, reflection and absorption in **cylindrical vials**, or straight rays with an index matching bath
* [Wave optics](wave_optics.md) for prints with features of a few µm
* CUDA and multithreaded CPU

## Which cases are supported?
For rays, only the standard case: a collimated projector with one ray through the center of each pixel, and round vials with a resin that does not scatter.

Use [Dr.TVAM](https://github.com/rgl-epfl/drtvam) for everything else, e.g. scattering resins, square vials, overprinting, other projectors or surface-aware optimization.

## Installation
Install [Julia](https://julialang.org/downloads/), open it, and run:
```julia
julia> using Pkg

julia> Pkg.add("SwissVAMyKnife")

julia> Pkg.add("CUDA") # only for Nvidia GPUs
```

Continue with the [Quick start](quickstart.md).
