# Notebooks of version 0.2
These are the original examples of version 0.2 to reproduce old results, e.g. of [Wechsler et al. 2024](https://doi.org/10.1364/OE.521322). They do not work with version 0.3, 
see [`examples`](../examples) for new prints.

| Notebook | | Time (RTX 3060, without installation) |
|---|---|---|
| 1_glass_vial_pattern_optimization | Radon transform and refraction at a glass vial | 6 min |
| 2_benchy_boat_optimization_ray_optics | **publication**: optimization with rays, simulated with rays and waves | 2 min |
| 3_wave_optics_optimization | **publication**: optimization with wave optics | 20 min |
| 4_realistic_pattern_optimization | Patterns for a real printer | 2 min |
| 5_optical_scattering_tomography | Measured scattering of a print | 1 min |
| 6_diffusion_TVAM | Diffusion of the inhibitor | 2 min |

## How to run them
Use exactly Julia 1.10.4, for example with [juliaup](https://github.com/JuliaLang/juliaup), and start it in this folder:
```bash
juliaup add 1.10.4
cd legacy
julia +1.10.4 --project=.
```
```julia
julia> using Pkg; Pkg.instantiate()

julia> using Pluto; Pluto.run()
```
The first start installs and compiles all packages. The warning about a circular dependency can be ignored. An Nvidia GPU with 12 GB memory is recommended.

## What is different to the original?
All versions are fixed in the `Manifest.toml`. SwissVAMyKnife is the registered version 0.2.3, and Optim, RadonKA, WaveOpticsPropagation and DiffImageRotation have the original versions, too. 
Only these things were changed:
* CUDA.jl 5.8.5 instead of 5.4.2, because the old version does not support current drivers. This required newer versions of Zygote (0.6.77), KernelAbstractions, Atomix and a few others.
* `packages` contains RadonKA 0.6.1 and DiffImageRotation 0.3.0. The code is unchanged, only their `Project.toml` allows the new version of Atomix.
* Packages which are not used by the notebooks were removed from the `Project.toml`.
* Notebook 6 has the arguments of `ParallelRayOptics` for version 0.2.3, and `Pkg.resolve()` was removed from notebooks 2 and 6.
