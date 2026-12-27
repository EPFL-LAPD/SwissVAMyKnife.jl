# SwissVAMyKnife.jl
[![CI](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/actions/workflows/CI.yml) [![codecov](https://codecov.io/gh/EPFL-LAPD/SwissVAMyKnife.jl/graph/badge.svg?token=JZYHT3P3B7)](https://codecov.io/gh/EPFL-LAPD/SwissVAMyKnife.jl) [![Documentation for stable version](https://img.shields.io/badge/docs-stable-blue.svg)](https://epfl-lapd.github.io/SwissVAMyKnife.jl/stable) [![Documentation for development version](https://img.shields.io/badge/docs-main-blue.svg)](https://epfl-lapd.github.io/SwissVAMyKnife.jl/dev)

Experimental, fast calculation of the patterns for [Tomographic Volumetric Additive Manufacturing](https://www.youtube.com/watch?v=ONBHkzimRbg) (TVAM): 
a projector illuminates a rotating vial with resin, and only the object receives enough light to polymerize.

<img src="docs/src/assets/benchy.png" alt="Pattern, dose and histogram of a 3D Benchy" width="900"/>

* **Fast**: 40 steps for a Benchy with 400³ voxels and 400 patterns take 12-18 s on an RTX 3060
* **Same config files** and output files as [Dr.TVAM](https://github.com/rgl-epfl/drtvam)
* Refraction, reflection and absorption in **cylindrical vials**, or straight rays with an index matching bath
* [Wave optics](https://epfl-lapd.github.io/SwissVAMyKnife.jl/dev/wave_optics) for prints with features of a few µm
* CUDA and multithreaded CPU, on Windows, Linux and macOS

## SwissVAMyKnife or Dr.TVAM?
For ray optics, this package only supports the standard case: a collimated projector, one ray per pixel, and round vials with a resin that does not scatter.
For everything else use [Dr.TVAM](https://github.com/rgl-epfl/drtvam), e.g. for scattering resins, square vials, overprinting or surface-aware optimization.

For the standard case both agree: the dose differs by less than 0.6 %, and the optimized prints have the same quality. Same settings, same GPU (RTX 3060), 40 steps:

| Benchy, 400³ voxels, 400 patterns | SwissVAMyKnife | Dr.TVAM 0.9 |
|---|---|---|
| index matched | 11.6 s | 185 s |
| cylindrical vial | 18.1 s | 174 s |

The times are without compilation. In a new session, the first print takes about 15 s longer. See the [comparison](https://epfl-lapd.github.io/SwissVAMyKnife.jl/dev/comparison) for all numbers.

## Installation
Install [Julia](https://julialang.org/downloads/), and run:
```julia
julia> using Pkg; Pkg.add("SwissVAMyKnife"); Pkg.add("CUDA")
```
CUDA is only required for Nvidia GPUs.

## Quick start
```julia
using SwissVAMyKnife, CUDA

# without a GPU: optimize("examples/gear.json")
result = optimize("examples/gear.json"; backend=CuArray)

result.patterns  # (resx, n_patterns, resy)
result.dose      # (resx, resy, resz)

# images for the projector
save_patterns("patterns", result.patterns)
```
or with Julia 1.12 from the command line:
```bash
julia -t auto -m SwissVAMyKnife examples/gear.json -D n_steps=20 --backend cuda
```

The [config file](examples/gear.json) contains the vial, the projector, the simulated volume (`sensor`), the target mesh and the loss. All lengths are in mm:
```json
{
    "vial": {"type": "cylindrical", "r_int": 7.6, "r_ext": 8.3, "ior": 1.58, "medium": {"ior": 1.4849, "extinction": 0.054}},
    "projector": {"type": "collimated", "n_patterns": 200, "resx": 300, "resy": 100, "pixel_size": 0.03},
    "sensor": {"scalex": 4.5, "scaley": 4.5, "scalez": 1.8, "film": {"resx": 150, "resy": 150, "resz": 60}},
    "target": {"filename": "gear.ply", "size": 4.0},
    "loss": {"type": "threshold", "tl": 0.8, "tu": 0.95},
    "n_steps": 30
}
```
More in the [documentation](https://epfl-lapd.github.io/SwissVAMyKnife.jl/dev).

## Examples
There are three [Pluto notebooks](examples):
* [Print a gear](examples/1_gear.jl) with a config file
* [3D Benchy](examples/2_benchy_index_matching.jl) with and without index matching bath, all settings in Julia
* [Wave optics](examples/3_wave_optics.jl) for a Benchy of 100 µm, and a comparison with OSMO

Download this repository, and then:
```julia
julia> using Pkg; Pkg.activate("examples"); Pkg.instantiate()

julia> using Pluto; Pluto.run()
```

## Version 0.3
Version 0.3 is a complete rewrite, code for 0.2 does not work anymore. Wave optics and OSMO are still included with a new interface, and the wave optics gives the same results as before.
Diffusion and optical scattering tomography were removed.

The old notebooks, including the ones of the [publication](#citation), are in the folder [`legacy`](legacy). They run with version 0.2.3 and the packages of that time.

## Development
File an [issue](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/issues) if you encounter any problems. If you need any help regarding TVAM in general, don't hesitate to contact us!

## Citation
If you use this software in academic work, please consider citing this [publication](https://opg.optica.org/oe/fulltext.cfm?uri=oe-32-8-14705&id=548744):
```bibtex
@article{Wechsler:24,
author = {Felix Wechsler and Carlo Gigli and Jorge Madrid-Wolff and Christophe Moser},
journal = {Opt. Express},
number = {8},
pages = {14705--14712},
publisher = {Optica Publishing Group},
title = {Wave optical model for tomographic volumetric additive manufacturing},
volume = {32},
month = {Apr},
year = {2024},
url = {https://opg.optica.org/oe/abstract.cfm?URI=oe-32-8-14705},
doi = {10.1364/OE.521322},
}
```
