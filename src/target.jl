"""
    voxelize(target::Target, sensor::Sensor)

`Array{Bool, 3}` with the size of the sensor, which is `true` for all voxels with a center inside of the mesh. The mesh has to be closed.
Overlapping parts are merged, and inner surfaces (with the normals towards the inside of the hole) are holes.
"""
function voxelize(target::Target, sensor::Sensor)
    isfile(target.filename) || throw(ArgumentError("the file `$(target.filename)` does not exist"))
    points, triangles = _read_mesh(target.filename)
    # points without any triangle do not count
    used = unique!(sort!(collect(Iterators.flatten(triangles))))
    isempty(used) && throw(ArgumentError("`$(target.filename)` does not contain any triangles"))

    if target.scale_and_center
        lo = ntuple(d -> minimum(i -> points[i][d], used), 3)
        hi = ntuple(d -> maximum(i -> points[i][d], used), 3)
        scale = target.size / maximum(hi .- lo)
        center = (target.box_center_x, target.box_center_y, target.box_center_z)
        points = [(p .- (lo .+ hi) ./ 2) .* scale .+ center for p in points]
    end
    return voxelize(points, triangles, sensor)
end

function _read_mesh(file)
    lowercase(last(splitext(file))) == ".ply" && return read_ply(file)
    mesh = load(file)
    points = [Float64.((p[1], p[2], p[3])) for p in coordinates(mesh)]
    # faces with more than 3 points are split into triangles
    triangles = [convert.(Int, (f[1], f[i], f[i+1])) for f in faces(mesh) for i in 2:length(f)-1]
    return points, triangles
end

voxelize(target::AbstractArray{<:Any, 3}, ::Sensor) = Array(target .> 0)

function voxelize(points::Vector{NTuple{3, Float64}}, triangles::Vector{NTuple{3, Int}}, sensor::Sensor)
    Nx, Ny, Nz = size(sensor)
    # coordinates in voxels, the centers of the voxels are integers
    points = [p ./ voxel_size(sensor) .+ (size(sensor) .+ 1) ./ 2 for p in points]

    # All positions where a line along z through the voxel centers passes the surface, and if it enters (1) or leaves (-1) there
    crossings = [Tuple{Float64, Int}[] for _ in 1:Nx, _ in 1:Ny]
    for (i, j, k) in triangles
        a, b, c = points[i], points[j], points[k]
        for y in max(1, ceil(Int, min(a[2], b[2], c[2]))):min(Ny, floor(Int, max(a[2], b[2], c[2])))
            for x in max(1, ceil(Int, min(a[1], b[1], c[1]))):min(Nx, floor(Int, max(a[1], b[1], c[1])))
                s₁, s₂, s₃ = _side(b, c, x, y), _side(c, a, x, y), _side(a, b, x, y)
                s₁[2] == s₂[2] == s₃[2] || continue
                area = s₁[1] + s₂[1] + s₃[1]
                area == 0 && continue
                z = (s₁[1] * a[3] + s₂[1] * b[3] + s₃[1] * c[3]) / area
                push!(crossings[x, y], (z, s₁[2] ? -1 : 1))
            end
        end
    end

    volume = zeros(Bool, Nx, Ny, Nz)
    n_open = Threads.Atomic{Int}(0)
    Threads.@threads for y in 1:Ny
        for x in 1:Nx
            line = sort!(crossings[x, y])
            winding = 0
            for n in eachindex(line)
                winding += line[n][2]
                (winding == 0 || n == length(line)) && continue
                for z in max(1, ceil(Int, line[n][1])):min(Nz, ceil(Int, line[n+1][1]) - 1)
                    volume[x, y, z] = true
                end
            end
            winding == 0 || Threads.atomic_add!(n_open, 1)
        end
    end
    n_open[] == 0 || @warn "The mesh is not closed or its normals are not consistent. The voxelized target could be wrong"
    return volume
end

# On which side of the line from a to b is (x, y)? Returns the signed area and the side. Both triangles at an edge get exactly the same result, 
# so a line through an edge is counted for exactly one of them.
function _side(a, b, x, y)
    swap = (a[1], a[2]) > (b[1], b[2])
    p, q = swap ? (b, a) : (a, b)
    area = (q[1] - p[1]) * (y - p[2]) - (q[2] - p[2]) * (x - p[1])
    return swap ? -area : area, (area ≥ 0) ⊻ swap
end
