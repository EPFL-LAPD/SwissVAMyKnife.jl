# Config files

The format is the one of [Dr.TVAM](https://drtvam.readthedocs.io). All lengths are in mm.

```json
{
    "vial": {
        "type": "cylindrical",
        "r_int": 7.6,
        "r_ext": 8.3,
        "ior": 1.58,
        "medium": {
            "ior": 1.4849,
            "extinction": 0.054
        }
    },
    "projector": {
        "type": "collimated",
        "n_patterns": 200,
        "resx": 300,
        "resy": 100,
        "pixel_size": 0.03
    },
    "sensor": {
        "scalex": 4.5,
        "scaley": 4.5,
        "scalez": 1.8,
        "film": {
            "resx": 150,
            "resy": 150,
            "resz": 60
        }
    },
    "target": {
        "filename": "gear.ply",
        "size": 4.0
    },
    "loss": {
        "type": "threshold",
        "tl": 0.8,
        "tu": 0.95
    },
    "n_steps": 30,
    "output": "results"
}
```

## `vial`
| Key | |
|---|---|
| `type` | `"cylindrical"` or `"index_matched"` |
| `r_int`, `r_ext` | inner and outer radius of a cylindrical vial |
| `ior` | refractive index of the wall of a cylindrical vial |
| `ior_surrounding` | refractive index around the vial, by default 1 |
| `r` | radius of an index matched vial |
| `medium.ior` | refractive index of the resin |
| `medium.extinction` | absorption coefficient of the resin in 1/mm |
| `medium.albedo` | has to be 0, scattering is not supported |

## `projector`
| Key | |
|---|---|
| `type` | `"collimated"` |
| `n_patterns` | number of patterns for 360° |
| `resx`, `resy` | number of pixels, `resy` is parallel to the axis of the vial |
| `pixel_size` | size of a pixel at the vial |
| `clockwise` | direction of the rotation, by default `false` |
| `motion`, `distance` | `"circular"`, and without influence |

The projector can be smaller or larger than the vial. Its center is at the center of the vial.

## `sensor`
The simulated volume, which is centered at the axis. It can be smaller than the vial, but it should contain the whole object.

| Key | |
|---|---|
| `scalex`, `scaley`, `scalez` | size of the volume |
| `film.resx`, `film.resy`, `film.resz` | number of voxels |

* The voxels need the same size in x and y.
* `scalez / resz` should be the pixel size or larger. There is one ray per pixel, so slices between two rows of the projector stay dark. A warning is shown in this case.

## `target`
| Key | |
|---|---|
| `filename` | a closed mesh as `.ply`, `.obj` or `.stl` (`.stl` does not work with Dr.TVAM), relative to the config file |
| `size` | length of the longest side |
| `box_center_x`, `box_center_y`, `box_center_z` | position of the center, by default 0 |
| `scale_and_center` | `false`: use the coordinates of the file |

## `loss`
`"type": "threshold"` is the default, see [`ThresholdLoss`](@ref) for the formula and its parameters `tl`, `tu`, `K`, `weight_object`, `weight_void`, `weight_limit`, 
`weight_sparsity`, `M` and `reduction`. The other option is `"type": "l2"`.

## Others
| Key | |
|---|---|
| `n_steps` | number of steps of the optimizer, by default 40 |
| `optimizer` | `{"type": "lbfgs"}`, optional with `m` and `search_it`, see [`LBFGS`](@ref). `{"type": "osmo"}` for comparisons, see [`OSMO`](@ref) |
| `time` | duration of the print, by default 1 |
| `output` | folder for the results |

## Differences to Dr.TVAM
* Settings of Dr.TVAM which are not supported and would change the result throw an error.
* `spp`, `spp_ref`, `spp_grad`, `max_depth`, `rr_depth`, `progressive`, `regular_sampling` and `transmission_only` are ignored. The result corresponds to 
  `"regular_sampling": true`, `"transmission_only": true` and `"spp": 1`.
* `filter_radon` is ignored, pixels which can not reach the object are always skipped.
* `film.resx` is the number of voxels in x. Dr.TVAM 0.9 swaps `resx` and `resy`, which only matters if they are different.
* With a cylindrical vial, the dose is larger by the factor `medium.ior^2 / ior_surrounding^2` for the same patterns, see [Comparison with Dr.TVAM](comparison.md). The optimized patterns are
  smaller by this factor. Nothing changes if they are normalized, but `weight_sparsity` needs to be adapted.
