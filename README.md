# seismic-kirchhoff-migration

Python implementation of **2D Kirchhoff seismic migration** — both post-stack and pre-stack variants — for use in seismic depth/time imaging workflows.

## Features

- **Post-stack Kirchhoff time migration** — with anti-aliasing weights and obliquity factor
- **Pre-stack Kirchhoff time migration (PSTM)** — double-square-root traveltime
- **Traveltime table computation** — finite-difference eikonal solver
- **Half-derivative pre-processing** — proper wavefield reconstruction
- **Aperture and anti-aliasing control**

## Quick Start

### Post-Stack Time Migration

```python
import numpy as np
from kirchhoff.migration import kirchhoff_poststack_time

# Stack section: shape (nx, nt)
stack = np.load("stacked_section.npy")
v_field = np.load("vrms_field.npy")  # shape (nx, nt) or (nt,)

migrated = kirchhoff_poststack_time(
    stack, dt=0.002, dx=25.0,
    vrms_field=v_field,
    aperture=3000.0,  # meters
    anti_alias=True
)
```

### Pre-Stack Time Migration

```python
from kirchhoff.migration import kirchhoff_prestack_time

# Common-offset panels: shape (n_offsets, nx, nt)
cos_data = np.load("common_offset_panels.npy")
offsets = np.arange(200, 3200, 200, dtype=float)

t_picks = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
v_picks = np.array([1500, 1650, 1900, 2150, 2400, 2650, 2900])

output_x = np.arange(0, 5000, 25.0)
output_t = np.arange(0, 3.0, 0.002)

pstm = kirchhoff_prestack_time(
    cos_data, dt=0.002, dx=25.0,
    offsets=offsets,
    vrms=v_picks, t_vrms=t_picks,
    output_x=output_x, output_t=output_t,
    aperture=2500.0
)
```

### Traveltime Table

```python
from kirchhoff.migration import compute_traveltime_table
import numpy as np

# Simple gradient model
vel_model = np.ones((200, 500)) * 2000.0
vel_model[100:, :] = 3000.0  # Two-layer model

tt = compute_traveltime_table(
    vel_model, dz=10.0, dx=10.0,
    source_x=2500.0,
    method="eikonal"
)
```

## Migration Workflow

```
Pre-stack:
1. Sort to CMP gathers
2. Velocity analysis → Vrms function
3. NMO correction + mute + stack OR
4. Pre-stack migration on common-offset panels
5. Offset stack of PSTM panels

Post-stack:
1. Stack (with NMO)
2. Kirchhoff post-stack time migration
3. Time-to-depth conversion
```

## Algorithm Notes

The Kirchhoff migration integral:

```
m(t0, x) = ∫ w(x') * [∂/∂t]^(1/2) d(x', t_diff(x, x', t0)) dx'
```

where `t_diff = sqrt(t0² + (Δx/v)²)` and `w` includes obliquity and geometric spreading corrections.

## References

- Schneider, W.A. (1978). *Integral formulation for migration in two and three dimensions*. Geophysics.
- Liner, C.L. (1991). *Theory of a 2-D migration based on the obliquity factor*. Geophysics.
- Yilmaz, Ö. (2001). *Seismic Data Analysis*, Chapter 4. SEG.

## License

The current version is proprietary. See [LICENSE](LICENSE) for usage terms. Earlier versions retain their original license terms.
