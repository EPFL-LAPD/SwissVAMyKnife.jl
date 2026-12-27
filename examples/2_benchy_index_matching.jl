### A Pluto.jl notebook ###
# v0.20.0

using Markdown
using InteractiveUtils

# ╔═╡ a5ad8760-ac73-5c58-825b-747aed59a8b8
md"""
# 3D Benchy with and without index matching bath
Here all settings are defined in Julia instead of a JSON file.
"""

# ╔═╡ 73f314ca-fc31-59be-8dce-2dc2b9f382be
begin
	# the environment of this folder
	using Pkg
	Pkg.activate(@__DIR__)
	Pkg.instantiate()
	using SwissVAMyKnife, CUDA, Plots, PlutoUI
end

# ╔═╡ 15171f5b-8479-5056-b19d-cf0684bd96b7
backend = CUDA.functional() ? CuArray : Array

# ╔═╡ b9777ed7-bacd-57ed-a43f-2bf925eb181c
md"""
The mesh is downloaded from the repository of Dr.TVAM (5.6 MB).
"""

# ╔═╡ 0048ddc4-cd65-5455-9a86-011e3c7c85b8
mesh = download("https://raw.githubusercontent.com/rgl-epfl/drtvam/main/docs/src/resources/benchy.ply", joinpath(mktempdir(), "benchy.ply"))

# ╔═╡ cb16782c-276d-5212-8a37-f5b9555f4904
resin = Medium(ior=1.4849, extinction=0.054)

# ╔═╡ dac6fef1-22f6-572a-900c-35529944bdd2
vials = (
	index_matched = IndexMatchedVial(r=7.6, medium=resin),
	cylindrical = CylindricalVial(r_int=7.6, r_ext=8.3, ior=1.58, medium=resin),
)

# ╔═╡ 9e4148fa-e5b3-53b2-a666-602f727cfc7c
projector = CollimatedProjector(n_patterns=200, resx=400, resy=200, pixel_size=0.025)

# ╔═╡ bbeaeb03-864b-574d-9a08-71c3c831f60b
sensor = Sensor(scalex=5, scaley=5, scalez=5, resx=200, resy=200, resz=200)

# ╔═╡ 8096f327-0566-5706-811f-260f537a4353
target = Target(filename=mesh, size=5)

# ╔═╡ 32f67743-1491-5682-8f9c-fcb9aa0364aa
results = map(vials) do vial
	config = PrintConfig(; vial, projector, sensor, target, loss=ThresholdLoss(tl=0.8, tu=0.95), n_steps=30)
	optimize(config; backend, verbose=false)
end

# ╔═╡ 7729e0f7-6275-52d7-b471-fe0a509e64d2
results.index_matched

# ╔═╡ 13185c94-738d-589d-bcc0-7f6b1d5e9e1b
results.cylindrical

# ╔═╡ 4f448d5f-3af6-5f2f-8b79-b0ca03e1e108
md"""
## Patterns
The glass vial acts as a lens. Therefore, the patterns without index matching bath are wider.
"""

# ╔═╡ 6a4024e2-fa20-561e-adee-7bc4a9eebb06
gray(x; kwargs...) = heatmap(x; aspect_ratio=:equal, color=:grays, axis=false, grid=false, kwargs...)

# ╔═╡ afd46cde-6241-59b8-ab43-b546931a8134
@bind i Slider(1:projector.n_patterns, show_value=true)

# ╔═╡ e2614d74-7690-541a-8208-7ea9062a9173
plot((gray(sqrt.(result.patterns[:, i, :]'); yflip=true, title=string(name), colorbar=false) for (name, result) in pairs(results))...; size=(900, 250))

# ╔═╡ 8fde24e3-b083-5d79-9a67-185a9d1c7289
md"""
## Dose
"""

# ╔═╡ 95563547-e051-56cb-9d4c-d16ec5481332
@bind z Slider(1:sensor.resz, default=75, show_value=true)

# ╔═╡ c9319b8b-4040-55f3-a5f2-433037eff20f
plot((gray(result.dose[:, :, z]'; title=string(name), clims=(0, 1)) for (name, result) in pairs(results))...; size=(900, 350))

# ╔═╡ 88eafcac-e02b-5ebf-874d-7894bcaccfce
function dose_histogram(result)
	bins = 0:0.01:1.1
	voxels(dose) = [max(count(d -> b ≤ d < b + step(bins), dose), 0.5) for b in bins]
	p = plot(; yscale=:log10, ylims=(1, Inf), xlabel="dose", ylabel="number of voxels", legend=:top)
	plot!(p, bins, voxels(result.dose[.!result.target]); seriestype=:steppost, linewidth=2, label="void")
	plot!(p, bins, voxels(result.dose[result.target]); seriestype=:steppost, linewidth=2, label="object")
	vline!(p, [metrics(result)["best_threshold"]]; color=:black, label="threshold")
end

# ╔═╡ 847a7009-dd10-56ca-b479-df58a14183e7
plot((dose_histogram(result) for result in results)...; size=(900, 350))

# ╔═╡ b6f95b5f-c6f2-5270-9ed4-14cf58ba3ae3
md"""
## What happens if the refraction is ignored?
The patterns for straight rays do not work in a vial without index matching bath:
"""

# ╔═╡ 63aff94a-bdd8-53aa-9198-483b8b51dabf
wrong_dose = simulate(PrintConfig(; vial=vials.cylindrical, projector, sensor, target), results.index_matched.patterns; backend)

# ╔═╡ ebfe5f60-8eb9-5e68-83a1-bc2449ce2272
plot(gray(results.index_matched.dose[:, :, z]'; title="with bath"), gray(wrong_dose[:, :, z]'; title="same patterns without bath"); size=(900, 350))

# ╔═╡ Cell order:
# ╟─a5ad8760-ac73-5c58-825b-747aed59a8b8
# ╠═73f314ca-fc31-59be-8dce-2dc2b9f382be
# ╠═15171f5b-8479-5056-b19d-cf0684bd96b7
# ╟─b9777ed7-bacd-57ed-a43f-2bf925eb181c
# ╠═0048ddc4-cd65-5455-9a86-011e3c7c85b8
# ╠═cb16782c-276d-5212-8a37-f5b9555f4904
# ╠═dac6fef1-22f6-572a-900c-35529944bdd2
# ╠═9e4148fa-e5b3-53b2-a666-602f727cfc7c
# ╠═bbeaeb03-864b-574d-9a08-71c3c831f60b
# ╠═8096f327-0566-5706-811f-260f537a4353
# ╠═32f67743-1491-5682-8f9c-fcb9aa0364aa
# ╠═7729e0f7-6275-52d7-b471-fe0a509e64d2
# ╠═13185c94-738d-589d-bcc0-7f6b1d5e9e1b
# ╟─4f448d5f-3af6-5f2f-8b79-b0ca03e1e108
# ╠═6a4024e2-fa20-561e-adee-7bc4a9eebb06
# ╠═afd46cde-6241-59b8-ab43-b546931a8134
# ╠═e2614d74-7690-541a-8208-7ea9062a9173
# ╟─8fde24e3-b083-5d79-9a67-185a9d1c7289
# ╠═95563547-e051-56cb-9d4c-d16ec5481332
# ╠═c9319b8b-4040-55f3-a5f2-433037eff20f
# ╠═88eafcac-e02b-5ebf-874d-7894bcaccfce
# ╠═847a7009-dd10-56ca-b479-df58a14183e7
# ╟─b6f95b5f-c6f2-5270-9ed4-14cf58ba3ae3
# ╠═63aff94a-bdd8-53aa-9198-483b8b51dabf
# ╠═ebfe5f60-8eb9-5e68-83a1-bc2449ce2272
