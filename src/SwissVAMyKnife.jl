module SwissVAMyKnife

using FileIO: load
using GeometryBasics: coordinates, faces
import JSON
using LinearAlgebra: axpy!, dot, rmul!
import MeshIO
import NPZ
import PNGFiles
using PrecompileTools: @setup_workload, @compile_workload
using ProgressMeter: Progress, next!, finish!
using RadonKA

export Medium, IndexMatchedVial, CylindricalVial, CollimatedProjector, Sensor, Target
export ThresholdLoss, L2Loss, LBFGS, PrintConfig, load_config
export PrintSystem, simulate, simulate!, project, project!, empty_patterns
export voxelize, optimize, metrics, iou, save_results, save_patterns, load_patterns

include("arrays.jl")
include("config.jl")
include("optics.jl")
include("ply.jl")
include("target.jl")
include("system.jl")
include("loss.jl")
include("optimize.jl")
include("output.jl")
include("main.jl")
include("precompile.jl")

end
