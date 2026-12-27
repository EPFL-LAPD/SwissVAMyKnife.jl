using LinearAlgebra, Random, SwissVAMyKnife, Test
using SwissVAMyKnife: NPZ, JSON

include("reference.jl")

const EXAMPLES = joinpath(@__DIR__, "..", "examples")

relative_error(a, b) = norm(a .- b) / norm(b)

# a cylinder with a hole
ring(sensor; r=1.5, hole=0.5, h=0.6) = [hole < hypot(x, y) < r && abs(z) < h 
    for x in range(-1, 1, 2sensor.resx+1)[2:2:end] .* sensor.scalex / 2, 
        y in range(-1, 1, 2sensor.resy+1)[2:2:end] .* sensor.scaley / 2,
        z in range(-1, 1, 2sensor.resz+1)[2:2:end] .* sensor.scalez / 2]

const RESIN = Medium(ior=1.48, extinction=0.2)
const CYLINDER = CylindricalVial(r_int=3, r_ext=3.5, ior=1.58, medium=RESIN)

function small_config(; vial=CYLINDER, projector=(;), sensor=(;), kwargs...)
    projector = CollimatedProjector(; n_patterns=20, resx=64, resy=12, pixel_size=0.1, projector...)
    sensor = Sensor(; scalex=4, scaley=4, scalez=1.6, resx=40, resy=40, resz=16, sensor...)
    return PrintConfig(; vial, projector, sensor, target=ring(sensor), kwargs...)
end

# results of the version 0.2.3, see `version_0.2/create.jl`
version_0_2(name, size) = reshape(collect(reinterpret(Float32, read(joinpath(@__DIR__, "version_0.2", name * ".bin")))), size)

random_patterns(config) = rand(Xoshiro(0), Float32, config.projector.resx, config.projector.n_patterns, config.projector.resy)

@testset "SwissVAMyKnife" begin
    @testset "Comparison with Dr.TVAM" begin
        for name in ("cylindrical", "index_matched")
            config = load_config(joinpath(@__DIR__, "drtvam", name * ".json"))
            drtvam = NPZ.npzread(joinpath(@__DIR__, "drtvam", name * ".npz"))
            to_julia(x) = permutedims(x, (3, 2, 1))
            @test voxelize(config.target, config.sensor) == (to_julia(drtvam["target"]) .> 0)
            # The refracted light of Dr.TVAM has an additional factor 1 / n²
            factor = name == "cylindrical" ? config.vial.medium.ior^2 : 1
            patterns = Float32.(permutedims(drtvam["patterns"], (3, 1, 2)) ./ 255)
            @test relative_error(simulate(config, patterns), factor .* to_julia(drtvam["dose"])) < 5e-3
            result = optimize(config; verbose=false)
            @test metrics(result)["iou"] ≈ drtvam["iou"][1] atol=0.01
            @test result.loss[1] ≈ drtvam["loss"][1] rtol=1e-4
            @test result.loss[10] < 1e-3 * result.loss[1] && drtvam["loss"][10] < 1e-3 * result.loss[1]
        end
    end

    @testset "Simulation" begin
        @testset "$name" for (name, config) in (
                "cylindrical" => small_config(),
                "index matched" => small_config(vial=IndexMatchedVial(r=2.9, medium=RESIN)),
                "clockwise, odd sizes" => small_config(projector=(n_patterns=7, resx=61, resy=9, clockwise=true), sensor=(resz=9,)),
                "lower index of the resin" => small_config(vial=CylindricalVial(r_int=3, r_ext=3.2, ior=1.5, medium=Medium(1.33, 0.3, 0), ior_surrounding=1.6)),
                "rectangular sensor" => small_config(sensor=(scalex=3, resx=30), time=2.5),
                "several rows per slice" => small_config(projector=(resy=16,), sensor=(resz=7,)),
                "projector higher than the sensor" => small_config(projector=(resy=40,)))
            patterns = random_patterns(config)
            system = PrintSystem(config)
            dose = simulate(system, patterns)
            @test relative_error(dose, Reference.simulate(config, patterns)) < 1e-3
            # adjoint
            volume = rand(Xoshiro(1), Float32, size(config.sensor))
            @test dot(Float64.(dose), volume) ≈ dot(Float64.(patterns), project(system, volume)) rtol=1e-5
        end

        # The voxels at the wall are not exact, but in total the energy is
        config = small_config(sensor=(scalex=8, scaley=8, resx=80, resy=80))
        patterns = random_patterns(config)
        dose, reference = simulate(config, patterns), Reference.simulate(config, patterns)
        inside = [hypot(x, y) < 2.8 for x in range(-3.95, 3.95, 80), y in range(-3.95, 3.95, 80)]
        @test relative_error(dose .* inside, reference .* inside) < 1e-3
        @test sum(dose) ≈ sum(reference) rtol=1e-2
        @test all(iszero, dose[1, 1, :])

        # absorbed energy of a single central ray, Beer-Lambert law and reflections with vertical incidence
        config = small_config(projector=(resx=65,))
        patterns = zeros(Float32, 65, 20, 12)
        patterns[33, 1, 5] = 1
        T = (1 - (0.58 / 2.58)^2) * (1 - (0.1 / 3.06)^2)
        energy = sum(simulate(config, patterns)) * 0.1^3
        @test energy ≈ 0.1^2 * T * exp(-0.2 * 1) * (1 - exp(-0.2 * 4)) rtol=1e-3

        @test_logs (:warn, r"7 slices are not illuminated") PrintSystem(small_config(projector=(resy=8, pixel_size=0.2), sensor=(resz=16,)))
        @test_throws ArgumentError PrintSystem(small_config(vial=IndexMatchedVial(r=3, medium=Medium(ior=1.4))))
        @test_throws DimensionMismatch simulate(small_config(), zeros(3, 3, 3))
    end

    @testset "Voxelization" begin
        sensor = Sensor(scalex=4, scaley=4, scalez=2, resx=40, resy=40, resz=30)
        target = Target(filename=joinpath(EXAMPLES, "gear.ply"), size=3.6)
        volume = voxelize(target, sensor)
        @test volume == reverse(volume; dims=3)
        @test !any(volume[20:21, 20:21, :])
        # area and height of the gear
        points, _ = SwissVAMyKnife.read_ply(target.filename)
        outline = points[1:240] .|> (p -> 1.8 .* p)
        area = sum(outline[i][1] * outline[i % 240 + 1][2] - outline[i][2] * outline[i % 240 + 1][1] for i in 1:240) / 2 - π * 0.72^2
        @test sum(volume[:, :, 15]) * 0.1^2 ≈ area rtol=0.02
        @test findall(z -> any(volume[:, :, z]), 1:30) == 7:24
        # position
        moved = Target(filename=target.filename, size=1.8, box_center_x=0.5, box_center_y=-0.5, box_center_z=0.2)
        center = [sum(I -> I[d], findall(voxelize(moved, sensor))) / sum(voxelize(moved, sensor)) for d in 1:3]
        @test center ≈ [20.5 + 5, 20.5 - 5, 15.5 + 3] atol=0.1

        mktempdir() do folder
            header(format, n=8, m=6) = """ply\nformat $format 1.0\ncomment test\nelement vertex $n\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red
                                  element face $m\nproperty list uchar uint vertex_index\nend_header\n"""
            corners = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            open(joinpath(folder, "ascii.ply"), "w") do io
                print(io, header("ascii"), join(("$x $y $z 255" for (x, y, z) in corners), "\n"), "\n", join(("4 " * join(q, " ") for q in quads), "\n"), "\n")
            end
            for (name, order) in (("little", htol), ("big", hton))
                open(joinpath(folder, name * ".ply"), "w") do io
                    print(io, header("binary_$(name)_endian"))
                    foreach(c -> (foreach(x -> write(io, order(x)), c); write(io, 0xff)), corners)
                    foreach(q -> (write(io, 0x04); foreach(i -> write(io, order(UInt32(i))), q)), quads)
                end
            end
            write(joinpath(folder, "cube.obj"), join(("v $x $y $z\n" for (x, y, z) in corners)) * 
                join(("f $(a+1) $(b+1) $(c+1)\nf $(a+1) $(c+1) $(d+1)\n" for (a, b, c, d) in quads)))
            # the edges of the triangles are exactly at the centers of many voxels
            for sensor in (Sensor(scalex=2, scaley=2, scalez=2, resx=20, resy=20, resz=20), Sensor(scalex=2.1, scaley=2.1, scalez=2.1, resx=21, resy=21, resz=21))
                cube = [abs(x) < 0.51 && abs(y) < 0.51 && abs(z) < 0.51 for x in range(-0.95, 0.95, 20), y in range(-0.95, 0.95, 20), z in range(-0.95, 0.95, 20)]
                sizes = sensor.resx == 20 ? (cube,) : ()
                for file in ("ascii.ply", "little.ply", "big.ply", "cube.obj")
                    result = voxelize(Target(filename=joinpath(folder, file)), sensor)
                    foreach(cube -> @test(result == cube), sizes)
                    @test sum(result) == 1000
                end
            end
            write(joinpath(folder, "wrong.ply"), "ply\nformat ascii 1.0\n")
            @test_throws ArgumentError voxelize(Target(filename=joinpath(folder, "wrong.ply")), sensor)
        end

        # overlapping cubes are merged, a cube with the opposite orientation is a hole
        cube(a, b) = [(x, y, z) for x in (a, b) for y in (a, b) for z in (a, b)]
        triangles = [t for (a, b, c, d) in ((1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)) for t in ((a, b, c), (a, c, d))]
        sensor = Sensor(scalex=2, scaley=2, scalez=2, resx=20, resy=20, resz=20)
        second = [t .+ 8 for t in triangles]
        @test sum(voxelize([cube(-0.8, 0.2); cube(-0.3, 0.7)], [triangles; second], sensor)) == 2 * 10^3 - 5^3
        @test sum(voxelize([cube(-0.8, 0.8); cube(-0.4, 0.4)], [triangles; reverse.(second)], sensor)) == 16^3 - 8^3
        @test_logs (:warn, r"not closed") voxelize(cube(-0.8, 0.8), triangles[1:end-2], sensor)
    end

    @testset "Optimization" begin
        for (loss, factor, min_iou) in ((ThresholdLoss(), 1e-3, 0.99), (L2Loss(), 0.3, 0.9),
                       (ThresholdLoss(tl=0.7, weight_sparsity=0.01, weight_void=2, reduction="mean"), 1e-2, 0.99))
            config = small_config(; loss)
            result = optimize(config; verbose=false)
            @test last(result.loss) < factor * first(result.loss)
            @test all(≥(0), result.patterns)
            @test size(result.patterns) == (64, 20, 12)
            @test result.dose ≈ simulate(config, result.patterns) rtol=1e-5
            @test metrics(result)["iou"] > min_iou
            # continue with the result
            again = optimize(PrintConfig((f === :n_steps ? 1 : getfield(config, f) for f in fieldnames(PrintConfig))...); patterns=result.patterns, verbose=false)
            @test first(again.loss) ≈ last(result.loss) rtol=1e-3
            @test occursin("IoU", sprint(show, MIME"text/plain"(), result))
        end

        # gradient of the losses
        x = Float32.(range(0, 1.3, 40))
        for loss in (ThresholdLoss(), ThresholdLoss(K=3, weight_limit=0.5, tl=0.3), L2Loss()), object in (true, false)
            f, g = SwissVAMyKnife._voxel_loss(loss, 1.0), SwissVAMyKnife._voxel_gradient(loss, 1.0)
            @test g.(x, object) ≈ [(f(xᵢ + 1f-2, object) - f(xᵢ - 1f-2, object)) / 2f-2 for xᵢ in x] atol=0.02
        end

        @test_throws ArgumentError optimize(small_config(target=nothing))
        @test_logs (:warn, r"higher than the projector") optimize(small_config(projector=(resy=6,), n_steps=1); verbose=false)
        config = small_config()
        empty_target = PrintConfig((f === :target ? zeros(40, 40, 16) : getfield(config, f) for f in fieldnames(PrintConfig))...)
        @test_throws ArgumentError optimize(empty_target)
    end

    @testset "OSMO" begin
        N = 32
        radius = [hypot(x - 16.5, y - 16.5) for x in 1:N, y in 1:N, z in 1:1]
        target = 2 .< radius .< 9
        config = PrintConfig(; vial=IndexMatchedVial(r=40, medium=Medium(1.5, 1e-4, 0)), projector=CollimatedProjector(n_patterns=40, resx=31, resy=1, pixel_size=1), 
                               sensor=Sensor(N, N, 1, N, N, 1), target, loss=ThresholdLoss(tl=0.7, tu=0.8), optimizer=OSMO(), n_steps=10)
        result = optimize(config; verbose=false)
        @test maximum(result.dose) ≈ 1
        @test result.dose ≈ simulate(config, result.patterns)
        # the same quality as version 0.2, but the center of the rotation was shifted by half a voxel
        old = version_0_2("osmo_dose", (N, N, 1))
        old_target = [2 < hypot(x - 17, y - 17) < 9 for x in 1:N, y in 1:N, z in 1:1]
        gap(dose, target) = minimum(dose[target]) - maximum(dose[.!target])
        @test gap(result.dose, target) ≈ gap(old, old_target) atol=0.02
        @test last(result.loss) < 0.1 * first(result.loss)
        config = PrintConfig((f === :loss ? L2Loss() : getfield(config, f) for f in fieldnames(PrintConfig))...)
        @test_throws ArgumentError optimize(config; verbose=false)
    end

    @testset "Wave optics" begin
        wave_config(sensor; angles=range(0, π, 13)[1:12], kwargs...) = WavePrintConfig(; sensor, wavelength=405e-6 / 1.5, angles, target=trues(size(sensor)), kwargs...)
        @testset "Comparison with version 0.2" begin
            # version 0.2 of the paper: patterns (height, lateral, angle), volumes (height, y, x)
            N = 25
            to_patterns(x) = reverse(permutedims(x, (2, 3, 1)); dims=3)
            to_volume(x) = permutedims(x, (3, 2, 1))
            config = wave_config(Sensor(30e-3, 30e-3, 30e-3, N, N, N); angles=range(0, π, 8)[1:7], depth=30e-3)
            patterns = to_patterns(version_0_2("wave_patterns", (N, N, 7)))
            system = WaveSystem(config)
            @test relative_error(simulate(system, patterns), to_volume(version_0_2("wave_dose", (N, N, N)))) < 5e-6
            gradient = SwissVAMyKnife.pattern_gradient!(similar(patterns), system, patterns, to_volume(version_0_2("wave_volume", (N, N, N))))
            @test relative_error(gradient, to_patterns(version_0_2("wave_gradient", (N, N, 7)))) < 5e-6
        end

        @testset "Gaussian beam" begin
            λ, w₀, L, N = 405e-6 / 1.5, 1.5e-3, 40e-3, 81
            config = wave_config(Sensor(L, L, L / 2, N, N, 41); angles=[0.0])
            x, z = (range(-L / 2, L / 2, 2n+1)[2:2:end] .* f for (n, f) in ((N, 1), (41, 0.5)))
            pattern = [exp(-(y^2 + z^2) / w₀^2) for y in x, _ in 1:1, z in z]
            w(x) = w₀ * sqrt(1 + (x * λ / (π * w₀^2))^2)
            dose = [(w₀ / w(x))^2 * exp(-2 * (y^2 + z^2) / w(x)^2) for x in x, y in x, z in z]
            @test w(L / 2) > 1.2 * w₀
            # not exact because of the paraxial approximation
            @test relative_error(simulate(config, Float32.(pattern)), dose) < 0.01
        end

        @testset "Gradient, size $(size(sensor))" for sensor in (Sensor(20e-3, 20e-3, 12e-3, 24, 24, 15), Sensor(20e-3, 20e-3, 8e-3, 25, 25, 8))
            config = wave_config(sensor)
            system = WaveSystem(config)
            patterns, direction = (rand(Xoshiro(i), Float32, sensor.resx, 12, sensor.resz) for i in 1:2)
            volume = randn(Xoshiro(3), Float32, size(sensor))
            loss(patterns) = dot(Float64.(volume), simulate(system, patterns))
            gradient = SwissVAMyKnife.pattern_gradient!(similar(patterns), system, patterns, volume)
            # the dose is quadratic, so this is exact
            @test dot(gradient, direction) ≈ (loss(patterns .+ 0.5f0 .* direction) - loss(patterns .- 0.5f0 .* direction)) rtol=1e-3
            # less memory
            small_system = WaveSystem(config; max_memory=1)
            @test size(small_system.fields, 3) == 1
            @test simulate(small_system, patterns) ≈ simulate(system, patterns)
            @test SwissVAMyKnife.pattern_gradient!(similar(patterns), small_system, patterns, volume) ≈ gradient
        end

        @testset "Optimization" begin
            sensor = Sensor(20e-3, 20e-3, 10e-3, 32, 32, 16)
            config = WavePrintConfig(; sensor, wavelength=405e-6 / 1.5, angles=range(0, π, 21)[1:20], target=ring(sensor; r=7e-3, hole=2.5e-3, h=3e-3), n_steps=15)
            result = optimize(config; verbose=false)
            @test last(result.loss) < 1e-3 * first(result.loss)
            @test issorted(result.loss; rev=true)
            @test metrics(result)["iou"] > 0.99
            @test all(≥(0), result.patterns)
            @test result.dose ≈ simulate(config, result.patterns)
        end
        @test_throws ArgumentError wave_config(Sensor(1, 2, 1, 10, 20, 10))
        @test_throws ArgumentError wave_config(Sensor(1, 1, 1, 10, 10, 10); angles=Float64[])
    end

    @testset "Config" begin
        file = joinpath(EXAMPLES, "gear.json")
        config = load_config(file, "n_steps" => 7, "loss.tl" => 0.6, "vial.ior_surrounding" => 1.33)
        @test config.vial == CylindricalVial(r_int=7.6, r_ext=8.3, ior=1.58, ior_surrounding=1.33, medium=Medium(ior=1.4849, extinction=0.054))
        @test config.projector == CollimatedProjector(n_patterns=200, resx=300, resy=100, pixel_size=0.03)
        @test size(config.sensor) == (150, 150, 60)
        @test config.loss == ThresholdLoss(tl=0.6, tu=0.95)
        @test config.n_steps == 7
        @test isfile(config.target.filename)
        @test load_config(file, "optimizer" => Dict("type" => "osmo")).optimizer == OSMO()
        @test load_config(joinpath(EXAMPLES, "gear_index_matched.json"), "loss" => Dict("type" => "l2")).loss == L2Loss()
        for change in ("vial.type" => "square", "vial.medium.albedo" => 0.5, "projector.type" => "telecentric", "projector.motion" => "linear",
                       "unknown" => 1, "vial.unknown" => 1, "final_sensor" => 1, "sensor.film.resx" => 100, "sensor.film.surface_aware" => true, 
                       "loss.type" => "l1", "loss.tl" => 0.99, "optimizer" => Dict("type" => "adam"), "projector.resx" => "a", "projector.resx" => 1.5,
                       "target.filename" => "missing.ply", "vial.r_ext" => 5, "n_steps" => 0, "sensor.scalez" => 50)
            @test_throws ArgumentError load_config(file, change)
        end
        dict = JSON.parsefile(file)
        for key in ("vial", "projector", "sensor", "target")
            @test_throws "`$key` is missing" load_config(filter(p -> p.first != key, dict); folder=EXAMPLES)
        end
        delete!(dict["projector"], "n_patterns")
        @test_throws "`projector.n_patterns` is missing" load_config(dict; folder=EXAMPLES)
        @test_logs (:info, r"One ray") load_config(file, "regular_sampling" => false)
        @test_logs (:warn, r"reflected rays") load_config(file, "transmission_only" => false)
        @test_throws ArgumentError load_config("missing.json")
    end

    @testset "Output and command line" begin
        mktempdir() do folder
            file = joinpath(@__DIR__, "drtvam", "cylindrical.json")
            arguments = [file, "-D", "output=$folder", "-D", "n_steps=3"]
            run_main(arguments) = redirect_stdout(() -> SwissVAMyKnife.main(arguments), devnull)
            @test run_main(arguments) == 0
            read_file(name) = NPZ.npzread(joinpath(folder, name))
            @test size(read_file("patterns.npz")["patterns"]) == (30, 16, 64)
            @test maximum(read_file("patterns_normalized_uint8.npz")["patterns"]) == 0xff
            @test size(read_file("final.npy")) == size(read_file("target.npy")) == (16, 40, 40, 1)
            @test length(read_file("loss.npy")) == 4
            iou = JSON.parsefile(joinpath(folder, "output_metrics.json"))["iou"]
            @test 0.5 < iou ≤ 1

            patterns, dose = load_patterns(joinpath(folder, "patterns.npz")), read_file("final.npy")
            @test run_main([arguments; "--patterns"; joinpath(folder, "patterns.npz")]) == 0
            @test read_file("final.npy") ≈ dose
            @test length(read_file("loss.npy")) == 1

            save_patterns(joinpath(folder, "images"), patterns)
            images = readdir(joinpath(folder, "images"); join=true)
            @test length(images) == 30
            @test maximum(abs, Float32.(SwissVAMyKnife.PNGFiles.load(images[3])) .- permutedims(patterns[:, 3, :]) ./ maximum(patterns)) < 1.01 / 255
        end
        @test_throws ArgumentError SwissVAMyKnife.main(["a.json", "--unknown"])
        @test_throws ArgumentError SwissVAMyKnife.main(["a.json", "-D", "n_steps"])
        @test_throws ArgumentError SwissVAMyKnife._backend("tpu")
        @test redirect_stdout(() -> SwissVAMyKnife.main(String[]), devnull) == 1
    end
end
