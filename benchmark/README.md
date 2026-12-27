# Comparison with Dr.TVAM
Requires a CUDA GPU and the mesh [benchy.ply](https://github.com/rgl-epfl/drtvam/blob/main/docs/src/resources/benchy.ply).

```bash
python -m venv env && env/bin/pip install drtvam==0.9.0
env/bin/python benchmark/run_drtvam.py benchy.ply benchmark/results

julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark -t auto benchmark/compare.jl benchmark/results       # GPU
julia --project=benchmark -t auto benchmark/compare.jl benchmark/results cpu
```
The largest case needs 8 GB of GPU memory with Dr.TVAM and 6 GB with this package. The results are in the [documentation](https://epfl-lapd.github.io/SwissVAMyKnife.jl/dev/comparison).
