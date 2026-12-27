# Real World Application
In this section we explain how we use this toolbox to print a real boat. 


## Resin Preparation
For the resin we use the commercial *Sartomer Arkema resin* which mainly consists of *Dipentaerythritol pentaaycrlate*.
As photo initiator we use TPO.
With a refractometer we measure the refractive index $n_\text{resin} = 1.4849$.
We pour the resin into a cup. The photoinitiator is mixed into Ethanol. This is shaken until the TPO is dissolved.
The ethanol with the TPO is mixed into the resin. It is mixed in a Kurabo Planetary Mixer for some minutes. 
In total, we mix roughly $15\mathrm{mg}$ of TPO into $40\mathrm{mL}$ of the resin.
With a spectrometer, we determine the absorbance at our printing wavelength $405\mathrm{nm}$ to be $A=0.2347/1\mathrm{cm}$. That means, $\mu = 54.04\mathrm{m}^{-1}$
Technically there is also absorption of the resin itself which does not contribute to the absorption but we determined it to be $A=1.92\mathrm{m^{-1}}$.
So we neglect this effect and assume all absorbed light is contributing to the polymerization.
```@raw html
<img src="../assets/container.jpeg" alt="" width="300"/>
```

## Glass Vial
As glass vials we use simple cylindrical vials which are not optimized for optical applications.
With a measurement calliper we determine the outer radius to be $R_\text{outer} = (8.3\pm0.01)\mathrm{mm}$ and the inner radius
$R_\text{inner} = (7.6\pm 0.01)\mathrm{mm}$. The refractive index is roughly $n_\text{vial}=1.58$.

```@raw html
<img src="../assets/vial.jpeg" alt="" width="300"/>
```


## DMD Characterization
We have a camera system which images the printing path at the center of the vial.
After our 4f printing optical system, the DMD pixel pitch is $13.79\mathrm{\mu m}$.


## Centering of DMD with respect to glass vial
Our rotation stage Zaber X-RSW60C with the drill bit holder wobbles significantly with the rotation angle. 
We just fit a function $f(x) = A \cdot \sin(x - o) + c$ to our measurements of the wobble. 
Fortunately, we just have to shift the DMD pattern for each angle by the respective amount to correct for this left-right-movement of the vial.

```@raw html
<img src="../assets/wobble.png" alt="" width="500"/>
```


## Config file
As target we use the [3D Benchy](https://3dbenchy.com/). All parameters above are in the config file: 
the size and the refractive index of the vial, the refractive index and the absorption of the resin, and the pixel size of the DMD.
```json
{
    "vial": {
        "type": "cylindrical",
        "r_int": 7.6,
        "r_ext": 8.3,
        "ior": 1.58,
        "medium": {"ior": 1.4849, "extinction": 0.05404}
    },
    "projector": {"type": "collimated", "n_patterns": 300, "resx": 1024, "resy": 768, "pixel_size": 0.01379},
    "sensor": {"scalex": 6, "scaley": 6, "scalez": 6, "film": {"resx": 400, "resy": 400, "resz": 400}},
    "target": {"filename": "benchy.ply", "size": 5},
    "loss": {"type": "threshold", "tl": 0.85, "tu": 0.95},
    "n_steps": 40,
    "output": "benchy"
}
```
Without an index matching bath, the correct sizes are important since a wrong scaling results in a low quality print.
