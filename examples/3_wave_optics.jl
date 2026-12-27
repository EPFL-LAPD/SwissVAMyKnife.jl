### A Pluto.jl notebook ###
# v0.20.0

using Markdown
using InteractiveUtils

# ╔═╡ 3ef7fc26-4b71-56f7-beb1-4853d9989f6d
md"""
# Wave optics
The features of small prints are only a few µm wide. Then diffraction matters, and rays are not a good model anymore. This notebook is the new version of the simulations in 
[Wechsler et al., *Wave optical model for tomographic volumetric additive manufacturing*, Opt. Express 32, 14705 (2024)](https://doi.org/10.1364/OE.521322).

The publication used 550³ voxels, which was only possible on a GPU with 80 GB. Here it is the smaller version with 180³ voxels. It needs about 2 minutes and 1 GB of memory on an RTX 3060.

The original notebooks for version 0.2 are in the folder [`legacy`](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl/tree/main/legacy).
"""

# ╔═╡ 1be52658-5e0d-5a9e-ab76-85548f74b008
begin
	# the environment of this folder
	using Pkg
	Pkg.activate(@__DIR__)
	Pkg.instantiate()
	using SwissVAMyKnife, CUDA, JLD2, Plots, PlutoUI
end

# ╔═╡ 6a866fa1-881e-5928-be8d-9dc10c4eee60
backend = CUDA.functional() ? CuArray : Array

# ╔═╡ 0331eecf-d9c4-5d94-ae9a-6d7092ccf6cf
md"""
## Target
The voxelized 3D Benchy of the publication, it is downloaded once.
"""

# ╔═╡ 50f5e829-76dd-5202-b8c2-2b9c542ea7e5
target = begin
	folder = Pkg.Artifacts.ensure_artifact_installed("3DBenchy_180", joinpath(@__DIR__, "Artifacts.toml"))
	JLD2.load(joinpath(folder, "benchy_100.jld2"), "target") .> 0
end;

# ╔═╡ f9543b34-a387-5b26-974a-2f26f0216cf3
md"""
## Settings
All lengths are in mm. The cube has a side length of 100 µm, so a voxel is 0.56 µm large. The wavelength is the one within the resin.

Light from the opposite side gives the same intensity, so half a rotation is enough.
"""

# ╔═╡ 8ae3fb53-6df5-5dce-9422-7a7d82e5f866
L = 0.1

# ╔═╡ bfcff1bb-cba3-5b42-a872-5ae3a1cd9769
wavelength = 405e-6 / 1.5

# ╔═╡ 883b9dcb-75fe-5eb2-9b1f-0729de71d3fe
sensor = Sensor(scalex=L, scaley=L, scalez=L, resx=180, resy=180, resz=180)

# ╔═╡ 2c4d875e-aa06-59d4-925c-c392b8ce2e4c
loss = ThresholdLoss(tl=0.65, tu=0.75)

# ╔═╡ 4067a800-c44d-5cdb-8906-946470067bd5
config = WavePrintConfig(; sensor, wavelength, angles=range(0, π, 200)[1:199], target, loss, n_steps=30)

# ╔═╡ 72c6dedf-b1ac-58eb-891f-246cae5bab5e
md"""
## Optimization
"""

# ╔═╡ 53a54c28-343c-572f-b3ad-dc56c8e9323d
result = optimize(config; backend, verbose=false)

# ╔═╡ b269c3d9-3ac7-5fde-a5ca-297de8e95f66
plot(0:config.n_steps, result.loss; yscale=:log10, xlabel="step", ylabel="loss", label=nothing, linewidth=2, size=(500, 300))

# ╔═╡ 7d3bb818-a0dd-546e-acec-36d6a16ec54d
gray(x; kwargs...) = heatmap(x; aspect_ratio=:equal, color=:grays, axis=false, grid=false, kwargs...)

# ╔═╡ 1078f65e-bec4-5437-b666-dcce57d5a3d2
@bind z Slider(1:sensor.resz, default=80, show_value=true)

# ╔═╡ 97de9b24-254b-58cf-af08-df937aa1796b
plot(gray(result.dose[:, :, z]'; title="dose", clims=(0, 1)), gray(result.dose[:, :, z]' .> 0.7; title="printed", colorbar=false), 
	gray(target[:, :, z]'; title="target", colorbar=false); layout=(1, 3), size=(900, 270))

# ╔═╡ ca2a12b9-5eb3-59c0-b029-7e23f42bbe10
function dose_histogram(dose; title="")
	bins = 0:0.01:1.1
	voxels(dose) = [max(count(d -> b ≤ d < b + step(bins), dose), 0.5) for b in bins]
	p = plot(; yscale=:log10, ylims=(1, Inf), xlabel="dose", ylabel="number of voxels", legend=:top, title)
	plot!(p, bins, voxels(dose[.!target]); seriestype=:steppost, linewidth=2, label="void")
	plot!(p, bins, voxels(dose[target]); seriestype=:steppost, linewidth=2, label="object")
end

# ╔═╡ 99d35ee5-9192-5377-82e2-f171c6f2c0c5
dose_histogram(result.dose)

# ╔═╡ 0055dfaf-8f03-51da-8abd-d497fcd7fab2
md"""
## Patterns
The patterns are the amplitude of the light in the plane of the axis. The intensity is `patterns .^ 2`.
"""

# ╔═╡ e2f92651-bc18-567a-9607-0b95938ccf0b
@bind i Slider(eachindex(config.angles), show_value=true)

# ╔═╡ a1c74f04-492c-5f32-9c26-21890da2fbcc
gray(result.patterns[:, i, :]'; yflip=true, title="amplitude", size=(450, 350))

# ╔═╡ ad9d9aab-7400-59ea-be47-ba06a64579cb
md"""
## Do we need wave optics?
Now we optimize the same object with rays, and print these patterns with diffraction. The amplitude is the square root of the intensity.
"""

# ╔═╡ bbf17224-f7bd-59a9-9c5e-c163c6fd70ac
ray_config = PrintConfig(; vial=IndexMatchedVial(r=1, medium=Medium(ior=1.5, extinction=0.001)), 
	projector=CollimatedProjector(n_patterns=200, resx=180, resy=180, pixel_size=L / 180), 
	sensor, target, loss, n_steps=30)

# ╔═╡ d22b305c-fcbf-523d-805b-f9db1d8d3125
ray_result = optimize(ray_config; backend, verbose=false)

# ╔═╡ 387f4486-da3d-5aa1-bd9f-5c9fd0e60ef3
ray_dose_with_diffraction = begin
	# all angles of a full rotation
	full_rotation = WavePrintConfig(; sensor, wavelength, angles=range(0, 2π, 201)[1:200], target, loss)
	dose = simulate(full_rotation, sqrt.(ray_result.patterns); backend)
	# the same average dose of the object as without diffraction
	dose .* (sum(ray_result.dose[target]) / sum(dose[target]))
end;

# ╔═╡ 0e35c2e5-4ceb-5827-b8a5-3268020fdc12
best_iou(dose) = maximum(iou(target, dose, threshold) for threshold in 0:0.01:1.3)

# ╔═╡ 8fd84d16-2511-5c3d-8d0b-3f3f57e55096
(rays = best_iou(ray_result.dose), rays_with_diffraction = best_iou(ray_dose_with_diffraction), wave_optics = best_iou(result.dose))

# ╔═╡ fa4eafb8-21d0-5dd7-879f-a874f368f259
plot(gray(ray_result.dose[:, :, z]'; title="rays"), gray(ray_dose_with_diffraction[:, :, z]'; title="same patterns, diffraction"), 
	gray(result.dose[:, :, z]'; title="wave optics"); layout=(1, 3), clims=(0, 1), size=(1000, 270))

# ╔═╡ 23ec4374-f570-54af-bcb3-656e0316cb58
plot(dose_histogram(ray_dose_with_diffraction; title="ray optical patterns"), dose_histogram(result.dose; title="wave optical patterns"); size=(900, 350))

# ╔═╡ 647b24e2-4a8a-517d-98a5-ed8950d70c29
md"""
## OSMO
Object-space model optimization ([Rackson et al. 2021](https://doi.org/10.1016/j.addma.2021.102367)) is another algorithm for ray optics. It is included as a reference for comparisons.
"""

# ╔═╡ 83ee7087-17d5-56cb-8a19-d49fd236e4ad
osmo_result = optimize(PrintConfig(; ray_config.vial, ray_config.projector, sensor, target, loss, optimizer=OSMO(), n_steps=30); backend, verbose=false)

# ╔═╡ 8232f600-efdb-5ad4-a668-aa5b3ce21e0c
plot(dose_histogram(osmo_result.dose; title="OSMO"), dose_histogram(ray_result.dose; title="L-BFGS"); size=(900, 350))

# ╔═╡ Cell order:
# ╟─3ef7fc26-4b71-56f7-beb1-4853d9989f6d
# ╠═1be52658-5e0d-5a9e-ab76-85548f74b008
# ╠═6a866fa1-881e-5928-be8d-9dc10c4eee60
# ╟─0331eecf-d9c4-5d94-ae9a-6d7092ccf6cf
# ╠═50f5e829-76dd-5202-b8c2-2b9c542ea7e5
# ╟─f9543b34-a387-5b26-974a-2f26f0216cf3
# ╠═8ae3fb53-6df5-5dce-9422-7a7d82e5f866
# ╠═bfcff1bb-cba3-5b42-a872-5ae3a1cd9769
# ╠═883b9dcb-75fe-5eb2-9b1f-0729de71d3fe
# ╠═2c4d875e-aa06-59d4-925c-c392b8ce2e4c
# ╠═4067a800-c44d-5cdb-8906-946470067bd5
# ╟─72c6dedf-b1ac-58eb-891f-246cae5bab5e
# ╠═53a54c28-343c-572f-b3ad-dc56c8e9323d
# ╠═b269c3d9-3ac7-5fde-a5ca-297de8e95f66
# ╠═7d3bb818-a0dd-546e-acec-36d6a16ec54d
# ╠═1078f65e-bec4-5437-b666-dcce57d5a3d2
# ╠═97de9b24-254b-58cf-af08-df937aa1796b
# ╠═ca2a12b9-5eb3-59c0-b029-7e23f42bbe10
# ╠═99d35ee5-9192-5377-82e2-f171c6f2c0c5
# ╟─0055dfaf-8f03-51da-8abd-d497fcd7fab2
# ╠═e2f92651-bc18-567a-9607-0b95938ccf0b
# ╠═a1c74f04-492c-5f32-9c26-21890da2fbcc
# ╟─ad9d9aab-7400-59ea-be47-ba06a64579cb
# ╠═bbf17224-f7bd-59a9-9c5e-c163c6fd70ac
# ╠═d22b305c-fcbf-523d-805b-f9db1d8d3125
# ╠═387f4486-da3d-5aa1-bd9f-5c9fd0e60ef3
# ╠═0e35c2e5-4ceb-5827-b8a5-3268020fdc12
# ╠═8fd84d16-2511-5c3d-8d0b-3f3f57e55096
# ╠═fa4eafb8-21d0-5dd7-879f-a874f368f259
# ╠═23ec4374-f570-54af-bcb3-656e0316cb58
# ╟─647b24e2-4a8a-517d-98a5-ed8950d70c29
# ╠═83ee7087-17d5-56cb-8a19-d49fd236e4ad
# ╠═8232f600-efdb-5ad4-a668-aa5b3ce21e0c
