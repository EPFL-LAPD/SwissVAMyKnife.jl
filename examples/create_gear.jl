# Creates the mesh `gear.ply`, a gear with a hole

function gear(; teeth=12, outer=1.0, inner=0.8, hole=0.4, height=0.7, n=20teeth)
    φ = 2π .* (0:n-1) ./ n
    r = [inner + (outer - inner) * clamp(1.5 * sin(teeth * φᵢ) + 0.5, 0, 1) for φᵢ in φ]
    ring(r, z) = [(rᵢ * cos(φᵢ), rᵢ * sin(φᵢ), z) for (rᵢ, φᵢ) in zip(r, φ)]
    # outside and hole at the bottom, and the same for the top
    points = [ring(r, 0.0); ring(fill(hole, n), 0.0); ring(r, height); ring(fill(hole, n), height)]
    triangles = NTuple{3, Int}[]
    # surface between two neighboring points of the rings a and b 
    function quad(a, b, i)
        j = (i + 1) % n
        push!(triangles, (a * n + i, a * n + j, b * n + j), (a * n + i, b * n + j, b * n + i))
    end
    for i in 0:n-1
        quad(0, 2, i) # outside
        quad(3, 1, i) # hole
        quad(1, 0, i) # bottom
        quad(2, 3, i) # top
    end
    return points, triangles
end

points, triangles = gear()
open(joinpath(@__DIR__, "gear.ply"), "w") do io
    print(io, "ply\nformat ascii 1.0\nelement vertex $(length(points))\nproperty float x\nproperty float y\nproperty float z\n",
          "element face $(length(triangles))\nproperty list uchar int vertex_indices\nend_header\n")
    foreach(p -> println(io, join(round.(p; digits=5), " ")), points)
    foreach(t -> println(io, "3 ", join(t, " ")), triangles)
end
