"""Create the reference with Dr.TVAM 0.9.0: the target, the dose of random patterns, and the loss of the optimization.

    python test/drtvam/create.py
"""
import copy, json, os, tempfile

import numpy as np
import drtvam, mitsuba as mi
from drtvam.optimize import load_scene, optimize

folder = os.path.dirname(os.path.abspath(__file__))
os.chdir(folder)

for name in ("cylindrical", "index_matched"):
    config = json.load(open(f"{name}.json"))
    scene = mi.load_dict(load_scene(copy.deepcopy(config)))
    p = config["projector"]
    # multiples of 1/255, smaller files
    patterns = np.random.default_rng(0).integers(0, 256, (p["n_patterns"], p["resy"], p["resx"]), dtype=np.uint8)
    params = mi.traverse(scene)
    params["target.vertex_positions"] += 1e5
    params["projector.active_data"] = mi.Float(patterns.astype(np.float32).ravel() / 255)
    params.update()
    integrator = mi.load_dict({"type": "volumeintegrator", "max_depth": 6, "rr_depth": 6, "transmission_only": True, "regular_sampling": True})
    dose = mi.render(scene, params, integrator=integrator, spp=1).numpy()[..., 0]
    with tempfile.TemporaryDirectory() as output:
        os.makedirs(os.path.join(output, "patterns"))
        optimize({**copy.deepcopy(config), "output": output})
        loss = np.load(os.path.join(output, "loss.npy"))
        target = np.load(os.path.join(output, "target.npy"))[..., 0].astype(np.uint8)
        iou = json.load(open(os.path.join(output, "output_metrics.json")))["iou"]
    np.savez_compressed(f"{name}.npz", patterns=patterns, dose=dose, target=target, loss=loss, iou=np.array([iou]))
