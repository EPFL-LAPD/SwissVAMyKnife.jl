# Only reduces the time to compile, the package itself works with any array type
module SwissVAMyKnifeCUDAExt

using SwissVAMyKnife, CUDA
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    if CUDA.functional()
        @compile_workload begin
            SwissVAMyKnife._precompile_print(CuArray)
        end
    end
end

end
