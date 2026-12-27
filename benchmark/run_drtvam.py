"""Run the prints of `configs.json` with Dr.TVAM. Start it first, `compare.jl` compares the results.

    python benchmark/run_drtvam.py folder/benchy.ply results
"""
import copy, json, os, sys, time

import numpy as np
import drtvam, mitsuba as mi, drjit as dr
from drtvam.optimize import load_scene, optimize

mesh, results = os.path.abspath(sys.argv[1]), sys.argv[2]
N_STEPS = 20


def config(resolution, n_patterns, vial, **_):
    medium = {"ior": 1.4849, "extinction": 0.054, "albedo": 0.0}
    vials = {"cylindrical": {"type": "cylindrical", "r_int": 7, "r_ext": 8, "ior": 1.5, "medium": medium},
             "index_matched": {"type": "index_matched", "r": 7, "medium": medium}}
    return {
        "vial": vials[vial],
        "projector": {"type": "collimated", "n_patterns": n_patterns, "resx": 2 * resolution, "resy": resolution,
                      "pixel_size": 4 / resolution, "motion": "circular", "distance": 20},
        "sensor": {"type": "dda", "scalex": 4, "scaley": 4, "scalez": 4,
                   "film": {"type": "vfilm", "resx": resolution, "resy": resolution, "resz": resolution}},
        "target": {"filename": mesh, "size": 4.0},
        "loss": {"type": "threshold", "tl": 0.80, "tu": 0.95},
        "n_steps": N_STEPS, "transmission_only": True, "regular_sampling": True, "spp": 1, "spp_ref": 1, "spp_grad": 1,
    }


def minimum_time(f, n=5):
    times = []
    for _ in range(n + 1):  # the first call also compiles
        dr.sync_thread()
        start = time.perf_counter()
        f()
        dr.sync_thread()
        times.append(time.perf_counter() - start)
    return min(times[1:])


for entry in json.load(open(os.path.join(os.path.dirname(__file__), "configs.json"))):
    folder = os.path.join(results, f"{entry['name']}_{entry['vial']}")
    os.makedirs(os.path.join(folder, "patterns"), exist_ok=True)
    c = config(**entry)
    json.dump(c, open(os.path.join(folder, "config.json"), "w"), indent=4)

    # a single simulation and its gradient, for random patterns
    scene = mi.load_dict(load_scene(copy.deepcopy(c)))
    params = mi.traverse(scene)
    params["target.vertex_positions"] += 1e5
    integrator = mi.load_dict({"type": "volumeintegrator", "max_depth": 6, "rr_depth": 6, "transmission_only": True, "regular_sampling": True})
    key = "projector.active_data"
    p = c["projector"]
    patterns = np.random.default_rng(0).random((p["n_patterns"], p["resy"], p["resx"]), dtype=np.float32)
    data = mi.Float(patterns.ravel())
    params[key] = data
    params.update()

    def simulate():
        global dose
        dose = mi.render(scene, params, integrator=integrator, spp=1)
        dr.eval(dose)

    t_simulate = minimum_time(simulate)
    np.savez(os.path.join(folder, "random_patterns.npz"), patterns=patterns)
    np.save(os.path.join(folder, "random_dose.npy"), dose.numpy())
    weights = mi.TensorXf(np.ones(dose.shape, dtype=np.float32))
    dr.enable_grad(data)
    params[key] = data
    params.update()

    def both():
        dr.set_grad(data, 0)
        loss = dr.sum(mi.render(scene, params, integrator=integrator, spp=1) * weights, axis=None)
        dr.backward(loss)
        dr.eval(dr.grad(data))

    t_gradient = max(minimum_time(both) - t_simulate, 0)
    del scene, params, data, weights, dose
    dr.flush_malloc_cache()

    # the full optimization. Only the kernels are counted, without tracing, compilation and saving
    times = {}
    for filter_radon in (False, True):
        output = os.path.join(folder, f"filter_{filter_radon}".lower())
        os.makedirs(os.path.join(output, "patterns"), exist_ok=True)
        try:
            optimize({**copy.deepcopy(c), "filter_radon": filter_radon, "output": output})
            times[f"optimize_filter_{filter_radon}".lower()] = np.load(os.path.join(output, "timing.npy")).sum() / 1000
        except RuntimeError as error:
            print("failed:", error)
        dr.flush_malloc_cache()

    times.update(simulate=t_simulate, gradient=t_gradient)
    json.dump(times, open(os.path.join(folder, "times.json"), "w"), indent=4)
    print(entry, times)
