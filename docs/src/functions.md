# Functions

## Settings
```@docs
load_config
PrintConfig
Medium
IndexMatchedVial
CylindricalVial
CollimatedProjector
Sensor
Target
ThresholdLoss
L2Loss
LBFGS
OSMO
```

## Optimization
```@docs
optimize
SwissVAMyKnife.PrintResult
metrics
iou
```

## Simulation
```@docs
PrintSystem
simulate
simulate!
project
project!
empty_patterns
voxelize
```

## Wave optics
```@docs
WavePrintConfig
WaveSystem
```

## Files
```@docs
save_results
save_patterns
load_patterns
```

## Internal functions
```@docs
SwissVAMyKnife.refract
SwissVAMyKnife.fresnel_reflection
SwissVAMyKnife.read_ply
SwissVAMyKnife.pattern_gradient!
```
