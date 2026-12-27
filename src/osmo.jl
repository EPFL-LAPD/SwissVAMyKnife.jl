# Object-space model optimization, for comparison. The variable is a model of the object. Voxels with a wrong dose are changed in the model, and its projections are the patterns.
function _optimize!(x, system::PrintSystem, target, config, ::OSMO; progress)
    (; loss, n_steps) = config
    loss isa ThresholdLoss || throw(ArgumentError("OSMO needs the loss \"threshold\", for the values `tl` and `tu`"))
    tl, tu = Float32(loss.tl), Float32(loss.tu)
    scale = _scale(loss, prod(size(config.sensor)))
    voxel_loss = _voxel_loss(loss, scale)

    sinogram = _empty_sinogram(system)
    dose, volume = _empty_volume(system), _empty_volume(system)
    model = _ramp_filter(target, system)

    # the projections of the model as patterns, scaled such that the maximum of the dose is 1
    function simulate_model!()
        copyto!(volume, model)
        project!(x, system, volume, sinogram)
        x .= max.(x, 0f0)
        simulate!(dose, system, x, sinogram)
        maximum_dose = maximum(dose)
        dose ./= maximum_dose
        x ./= maximum_dose
        return nothing
    end

    simulate_model!()
    losses = [_sum(voxel_loss, dose, target)]
    for _ in 1:n_steps
        _map!((m, d, t) -> t ? m : m - max(d - tl, 0f0), model, model, dose, target)
        simulate_model!()
        _map!((m, d, t) -> t ? m + max(tu - d, 0f0) : m, model, model, dose, target)
        push!(losses, _sum(voxel_loss, dose, target))
        next!(progress; showvalues=[("loss", round(last(losses); sigdigits=5))])
    end
    finish!(progress)
    return losses
end

# the start is a filtered target, as for the filtered backprojection
function _ramp_filter(target, system)
    Nx, Ny, _ = size(target)
    ramp = system.backend(Float32[hypot(fx, fy) for fx in fftfreq(Nx), fy in fftfreq(Ny)])
    x = ComplexF32.(target)
    plan = plan_fft!(x, (1, 2))
    plan * x
    x .*= ramp
    plan \ x
    model = max.(real.(x), 0f0)
    model ./= maximum(model)
    return model
end
