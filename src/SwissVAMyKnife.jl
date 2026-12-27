module SwissVAMyKnife

using AbstractFFTs: fftfreq, plan_fft!
using Atomix: @atomic
import FFTW
using FileIO: load
using GeometryBasics: coordinates, faces
import JSON
import KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const, get_backend
using LinearAlgebra: axpy!, dot, rmul!
import MeshIO
import NPZ
import PNGFiles
using PrecompileTools: @setup_workload, @compile_workload
using ProgressMeter: Progress, next!, finish!
using RadonKA

export Medium, IndexMatchedVial, CylindricalVial, CollimatedProjector, Sensor, Target
export ThresholdLoss, L2Loss, LBFGS, OSMO, PrintConfig, load_config
export PrintSystem, simulate, simulate!, project, project!, empty_patterns
export WavePrintConfig, WaveSystem
export voxelize, optimize, metrics, iou, save_results, save_patterns, load_patterns

include("arrays.jl")
include("config.jl")
include("optics.jl")
include("ply.jl")
include("target.jl")
include("system.jl")
include("loss.jl")
include("optimize.jl")
include("osmo.jl")
include("wave_optics.jl")
include("output.jl")
include("main.jl")
include("precompile.jl")

end
