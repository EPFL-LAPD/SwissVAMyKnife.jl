# Background on Volumetric Additive Manufacturing
Volumetric Additive Manufacturing in general is about 3D printing arbitrary shapes and objects.
This toolbox solves some of the optimization challenges around TVAM.

## Tomographic Volumetric Additive Manufacturing (TVAM)
Tomographic Volumetric Additive Manufacturing is an emerging 3D printing technology that uses light to create 3D objects.
The technology is based on the principles of tomography, which is a technique for creating 3D images of the internal structures of objects by taking a large number of 2D X-ray images from different angles and then using these images to reconstruct a 3D image of the object.
In TVAM the object is not imaged, but rather the 3D object is created directly from the 2D images which are projected into a volume of photosensitive material.
Of course, this would smear light into all regions of the resin and create a solid block of material.
However, polymerization is inhibited by oxygen or other inhibitors. Hence, the region only polymerizes where the light intensity is high enough to overcome the polymerization threshold.

The process is illustrated in the figure below.
```@raw html
<img src="../assets/principle.png" alt="" width="600"/>
```

### Central Question
The central question in TVAM is: what are the light patterns such that the desired 3D object is created in the resin?
In other words, void regions should receive less light than the polymerization threshold, and object regions more.

Mathematically, we seek to find a set of light patterns $P$ such that the light intensity $I$ in the resin satisfies the following constraints:

$$\mathcal{L} = \underbrace{\sum_{v \,\in\,\text{object}} |\text{ReLu}(T_U - I_v)|^K}_\text{force object polymerization}+\underbrace{\sum_{v\,\notin\,\text{object}} |\text{ReLu}(I_v - T_L) |^K}_{\text{keep empty space unpolymerized}}+$$
$$+\underbrace{\sum_{v \,\in\,\text{object}} |\text{ReLu}(I_v - 1)|^K}_{\text{avoid overpolymerization}} +\underbrace{\sum_{p \,\in\,\text{patterns}} |P_p|^4}_{\text{avoid sparse patterns}}$$

The propagation operator $\mathcal{P}$ describes how the light of the patterns is distributed in the resin. Normally it is ray tracing, see [Light in the vial](physics.md). For very small prints it is [wave optics](wave_optics.md).

$$I = \mathcal{P} P$$

The last term is optional (`weight_sparsity`), see [`ThresholdLoss`](@ref) for all parameters.

### Optimization
The light patterns $P$ which minimize the loss $\mathcal{L}$ are found with a gradient-based optimizer.
In each step we set the patterns to non-negative values since light intensity cannot be negative.
We use `L-BFGS`, a quasi-Newton method which approximates the curvature with the previous steps and which works well for a large number of pixels.

Each step requires three ray tracings:
1. the dose of the current patterns
2. the gradient of the loss with respect to the patterns, by the adjoint operation: all rays are traced backwards through the gradient of the dose
3. the change of the dose along the new direction. Since the propagation is linear, the loss for any step size is known without further ray tracing.
