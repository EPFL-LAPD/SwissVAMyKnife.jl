# MeshIO.jl can not read all variants of PLY files

const PLY_TYPES = Dict("char" => Int8, "uchar" => UInt8, "short" => Int16, "ushort" => UInt16, "int" => Int32, "uint" => UInt32, 
                       "float" => Float32, "double" => Float64, "int8" => Int8, "uint8" => UInt8, "int16" => Int16, "uint16" => UInt16, 
                       "int32" => Int32, "uint32" => UInt32, "float32" => Float32, "float64" => Float64)

struct PLYProperty
    name::String
    type::DataType
    # type of the length of a list, `Nothing` for a single value
    length_type::DataType
end

"""
    read_ply(file)

Return the points and the triangles of a PLY file. Faces with more points are split into triangles.
"""
read_ply(file::AbstractString) = open(io -> _read_ply(io, file), file)

function _read_ply(io, file)
    invalid(reason) = throw(ArgumentError("`$file` is not a valid PLY file: $reason"))
    strip(readline(io)) == "ply" || invalid("it does not start with `ply`")
    format = ""
    elements = Tuple{String, Int, Vector{PLYProperty}}[]
    while true
        eof(io) && invalid("the header does not end")
        words = split(readline(io))
        isempty(words) && continue
        if words[1] == "format"
            format = words[2]
        elseif words[1] == "element"
            push!(elements, (words[2], parse(Int, words[3]), PLYProperty[]))
        elseif words[1] == "property"
            property = words[2] == "list" ? PLYProperty(words[5], PLY_TYPES[words[4]], PLY_TYPES[words[3]]) : 
                                            PLYProperty(words[3], PLY_TYPES[words[2]], Nothing)
            push!(last(elements)[3], property)
        elseif words[1] == "end_header"
            break
        end
    end
    next_value = if format == "ascii"
        words = Iterators.Stateful(Iterators.flatten(split(line) for line in eachline(io)))
        T -> (w = popfirst!(words); T <: Integer ? parse(T, w) : T(parse(Float64, w)))
    elseif format == "binary_little_endian"
        T -> ltoh(read(io, T))
    elseif format == "binary_big_endian"
        T -> ntoh(read(io, T))
    else
        invalid("unknown format `$format`")
    end

    points, triangles = NTuple{3, Float64}[], NTuple{3, Int}[]
    for (name, n, properties) in elements
        if name == "vertex"
            order = [findfirst(p -> p.name == c, properties) for c in ("x", "y", "z")]
            any(isnothing, order) && invalid("the vertices have no x, y and z")
            values = zeros(length(properties))
            for _ in 1:n
                for (i, p) in enumerate(properties)
                    if p.length_type == Nothing
                        values[i] = next_value(p.type)
                    else
                        foreach(_ -> next_value(p.type), 1:next_value(p.length_type))
                    end
                end
                push!(points, (values[order[1]], values[order[2]], values[order[3]]))
            end
        else
            indices = Int[]
            for _ in 1:n, p in properties
                if p.length_type == Nothing
                    next_value(p.type)
                    continue
                end
                resize!(indices, next_value(p.length_type))
                foreach(i -> (indices[i] = next_value(p.type)), eachindex(indices))
                if name == "face" && p.name in ("vertex_indices", "vertex_index")
                    all(i -> 0 ≤ i < length(points), indices) || invalid("a face contains a point which does not exist")
                    append!(triangles, ((indices[1], indices[i], indices[i+1]) .+ 1 for i in 2:length(indices)-1))
                end
            end
        end
    end
    return points, triangles
end
