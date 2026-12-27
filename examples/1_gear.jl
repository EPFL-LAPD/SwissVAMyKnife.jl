### A Pluto.jl notebook ###
# v0.20.0

using Markdown
using InteractiveUtils

# ╔═╡ 1992385e-2885-5251-a128-abcfb21b6de4
md"""
# Print a gear
All settings are in the file `gear.json`. The config files of Dr.TVAM have the same format.
"""

# ╔═╡ ee8c225a-2b36-5019-a833-76ff9471509a
begin
	# the environment of this folder
	using Pkg
	Pkg.activate(@__DIR__)
	Pkg.instantiate()
	using SwissVAMyKnife, CUDA, Plots, PlutoUI
end

# ╔═╡ d39df85f-4fb9-543d-9995-8d46e0983501
md"""
The patterns are calculated on the GPU if there is one, otherwise on the CPU.
"""

# ╔═╡ 91f8cdbd-f2d0-55cf-889f-457d3f567fae
backend = CUDA.functional() ? CuArray : Array

# ╔═╡ eda932fa-614d-55d3-bcb9-39c2f958efa7
config = load_config(joinpath(@__DIR__, "gear.json"), "output" => joinpath(@__DIR__, "gear_output"))

# ╔═╡ 120926c8-2dae-59f0-bab2-6d4297121608
result = optimize(config; backend, verbose=false)

# ╔═╡ f0d703a7-30e6-5dd7-8fbd-c854ab8742ae
md"""
## Patterns
The size is `(resx, n_patterns, resy)`.
"""

# ╔═╡ e9204aa2-3145-5835-bf16-fe4db7797a32
gray(x; kwargs...) = heatmap(x; aspect_ratio=:equal, color=:grays, axis=false, grid=false, kwargs...)

# ╔═╡ 83626c7f-f961-5c97-b929-5955beb4be50
@bind i Slider(1:size(result.patterns, 2), show_value=true)

# ╔═╡ 0d8cb83d-9e5c-5acd-baa7-8c48ec8b33e7
gray(result.patterns[:, i, :]'; yflip=true, size=(700, 250))

# ╔═╡ 2aeb16f3-a160-52fc-9329-115e230dfaff
md"""
## Dose
The size is `(resx, resy, resz)`, the same as for the sensor.
"""

# ╔═╡ 2f8ac37b-2673-55f5-8925-8955ba952640
@bind z Slider(1:size(result.dose, 3), default=30, show_value=true)

# ╔═╡ b9da71c8-43e0-5909-84fb-3d83124d3ff3
@bind threshold Slider(0:0.01:1.2, default=round(metrics(result)["best_threshold"]; digits=2), show_value=true)

# ╔═╡ d265406c-f99b-5934-a230-2b50042c93f3
plot(gray(result.target[:, :, z]'; title="target"),
	 gray(result.dose[:, :, z]'; title="dose", clims=(0, 1)),
	 gray(result.dose[:, :, z]' .> threshold; title="print", clims=(0, 1)); layout=(1, 3), size=(1000, 280))

# ╔═╡ 174d89ec-1c8a-5eab-a2bb-eabc8a11aa56
function dose_histogram(result)
	bins = 0:0.01:1.1
	voxels(dose) = [max(count(d -> b ≤ d < b + step(bins), dose), 0.5) for b in bins]
	p = plot(; yscale=:log10, ylims=(1, Inf), xlabel="dose", ylabel="number of voxels", legend=:top)
	plot!(p, bins, voxels(result.dose[.!result.target]); seriestype=:steppost, linewidth=2, label="void")
	plot!(p, bins, voxels(result.dose[result.target]); seriestype=:steppost, linewidth=2, label="object")
	vline!(p, [metrics(result)["best_threshold"]]; color=:black, label="threshold")
end

# ╔═╡ b581aa98-80a5-5034-ad46-0601f9ede209
dose_histogram(result)

# ╔═╡ 96afdac9-5fbe-5c31-819c-cf3bf91ee568
metrics(result)

# ╔═╡ 8ceadc69-4b56-5396-a5d8-bcfe794004af
md"""
## Images for the projector
The arrays are already in `gear_output`, because the config contains `output`.
"""

# ╔═╡ 8e6bb59a-6cfd-5907-8ab9-b31491025b9e
save_patterns(joinpath(@__DIR__, "gear_output", "patterns"), result.patterns)

# ╔═╡ Cell order:
# ╟─1992385e-2885-5251-a128-abcfb21b6de4
# ╠═ee8c225a-2b36-5019-a833-76ff9471509a
# ╟─d39df85f-4fb9-543d-9995-8d46e0983501
# ╠═91f8cdbd-f2d0-55cf-889f-457d3f567fae
# ╠═eda932fa-614d-55d3-bcb9-39c2f958efa7
# ╠═120926c8-2dae-59f0-bab2-6d4297121608
# ╟─f0d703a7-30e6-5dd7-8fbd-c854ab8742ae
# ╠═e9204aa2-3145-5835-bf16-fe4db7797a32
# ╠═83626c7f-f961-5c97-b929-5955beb4be50
# ╠═0d8cb83d-9e5c-5acd-baa7-8c48ec8b33e7
# ╟─2aeb16f3-a160-52fc-9329-115e230dfaff
# ╠═2f8ac37b-2673-55f5-8925-8955ba952640
# ╠═b9da71c8-43e0-5909-84fb-3d83124d3ff3
# ╠═d265406c-f99b-5934-a230-2b50042c93f3
# ╠═174d89ec-1c8a-5eab-a2bb-eabc8a11aa56
# ╠═b581aa98-80a5-5034-ad46-0601f9ede209
# ╠═96afdac9-5fbe-5c31-819c-cf3bf91ee568
# ╟─8ceadc69-4b56-5396-a5d8-bcfe794004af
# ╠═8e6bb59a-6cfd-5907-8ab9-b31491025b9e
