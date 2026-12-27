# Comparison with Dr.TVAM

Everything was measured with an RTX 3060 (12 GB) and a Ryzen 9 5900X, Dr.TVAM 0.9.0 (Mitsuba 3.9.1) and Julia 1.13. Dr.TVAM used its fastest settings: `spp=1`, `regular_sampling`, `transmission_only`, and 
`filter_radon` for the optimizations. The scripts are in the folder [`benchmark`](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/tree/main/benchmark).

## Speed
The Benchy with 400 × 400 pixels, 400 patterns, 400 × 400 × 400 voxels and 40 steps, similar to the benchmark in the README of Dr.TVAM:

| Vial | SwissVAMyKnife | Dr.TVAM |
|---|---|---|
| index matched | 11.6 s | 185 s |
| cylindrical | 18.1 s | 174 s |

Dr.TVAM's README reports about 2 min for its own benchmark on the same GPU, and 3 min 17 s for the old Julia version.

A single simulation and its gradient, where all pixels of the projector are used:

| Vial | Voxels | Pixels × patterns | Simulation | Dr.TVAM | Gradient | Dr.TVAM |
|---|---|---|---|---|---|---|
| cylindrical | 100 × 100 × 100 | 200 × 100 × 100 | 1.9 ms | 16.5 ms | 1.2 ms | 11.7 ms |
| index matched | 100 × 100 × 100 | 200 × 100 × 100 | 0.9 ms | 12.7 ms | 1.2 ms | 9.3 ms |
| cylindrical | 200 × 200 × 200 | 400 × 200 × 200 | 18.0 ms | 201.6 ms | 9.0 ms | 112.7 ms |
| index matched | 200 × 200 × 200 | 400 × 200 × 200 | 8.5 ms | 174.4 ms | 7.7 ms | 76.0 ms |
| cylindrical | 300 × 300 × 300 | 600 × 300 × 360 | 84.7 ms | 1256.1 ms | 46.0 ms | 642.6 ms |
| index matched | 300 × 300 × 300 | 600 × 300 × 360 | 41.1 ms | 1194.9 ms | 36.5 ms | 427.2 ms |

An optimization with 20 steps, with the IoU of the result:

| Vial | Voxels | SwissVAMyKnife | Dr.TVAM | SwissVAMyKnife on the CPU | IoU | IoU Dr.TVAM |
|---|---|---|---|---|---|---|
| cylindrical | 100 × 100 × 100 | 0.13 s | 0.32 s | 1.48 s | 1.0000 | 1.0000 |
| index matched | 100 × 100 × 100 | 0.08 s | 0.23 s | 1.25 s | 1.0000 | 1.0000 |
| cylindrical | 200 × 200 × 200 | 0.95 s | 5.33 s | 8.10 s | 1.0000 | 1.0000 |
| index matched | 200 × 200 × 200 | 0.56 s | 5.29 s | 5.99 s | 1.0000 | 1.0000 |
| cylindrical | 300 × 300 × 300 | 4.40 s | 32.71 s | 37.44 s | 1.0000 | 1.0000 |
| index matched | 300 × 300 × 300 | 2.50 s | 33.31 s | 25.48 s | 1.0000 | 1.0000 |

These are the times without compilation. SwissVAMyKnife has to compile its GPU code in each new Julia session: a print with 200 × 200 × 200 voxels, started from the command line, takes 18 s in total, and 9 s with Dr.TVAM. 
All further prints in the same session are fast.

## Accuracy
The dose of random patterns, compared with an independent and slow ray tracer with `Float64`. The numbers are the relative differences ``\lVert a - b \rVert / \lVert b \rVert``:

| Case | SwissVAMyKnife | Dr.TVAM |
|---|---|---|
| Benchy, cylindrical vial | 0.001 % | 0.36 % |
| index matched vial | 0.01 % | 0.18 % |
| lower refractive index of the resin (1.33), strong absorption (1/mm) | 0.08 % | 0.53 % |
| sensor larger than the vial, without the voxels at the wall | 0.02 % | 0.20 % |

* Voxels at the wall of the vial are either completely inside or outside. This only matters if the sensor is larger than the vial.
* The voxelized targets are identical, except for voxels with the center exactly on the surface.
* The tests of this package contain results of Dr.TVAM.

## Different scale of the dose
In a cylindrical vial, the dose of Dr.TVAM is smaller by the factor $1 / n_\text{resin}^2$ (in air). For a single ray, the absorbed energy should be 
``P \Delta^2 T (1 - e^{-\mu s})``, which is the result of SwissVAMyKnife. In Dr.TVAM, the ray also gets the factor $1/n^2$ which is correct for the radiance of a refracted ray, but not for its power.

It is the same constant for all rays. So the normalized patterns, the IoU and all relative numbers are not affected. It only matters for the absolute dose, and for `weight_sparsity`.
