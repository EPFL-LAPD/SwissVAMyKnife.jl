# A small print, compiled during the installation of the package
function _precompile_print(backend)
    # an octahedron
    points = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    triangles = [(1, 3, 5), (3, 2, 5), (2, 4, 5), (4, 1, 5), (3, 1, 6), (2, 3, 6), (4, 2, 6), (1, 4, 6)]
    projector = CollimatedProjector(n_patterns=4, resx=16, resy=8, pixel_size=0.3)
    sensor = Sensor(scalex=4, scaley=4, scalez=4, resx=8, resy=8, resz=8)
    medium = Medium(ior=1.48, extinction=0.1)
    target = voxelize(points, triangles, sensor)
    for vial in (IndexMatchedVial(; r=4, medium), CylindricalVial(; r_int=4, r_ext=5, ior=1.5, medium))
        config = PrintConfig(; vial, projector, sensor, target, n_steps=3)
        result = optimize(config; backend, verbose=false)
        metrics(result)
    end
    return nothing
end

@setup_workload begin
    @compile_workload begin
        _precompile_print(Array)
    end
end
