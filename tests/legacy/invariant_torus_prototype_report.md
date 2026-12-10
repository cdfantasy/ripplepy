# Invariant-torus prototype — first result

Prototype: `tests/invariant_torus_prototype.py` (standalone; no production
code changed).

## Case

- device: CN-H1, nfp=3
- currents (kA): [50, 5, 0, -80, -40]
- target: one traced field line at dr=0.073 m
- traced geometry: a≈0.1014 m, iota≈1.1338
- surface representation: polar around the helical axis,
  X(theta,phi) = C(phi) + r(theta,phi) (cos theta, sin theta)
- r Fourier modes: m=0..4, n=-3..3
- equation solved: dX/dphi + theta_dot dX/dtheta = V(X)
  where V=(R B_R/B_phi, R B_Z/B_phi)

## Result

| quantity | value |
|---|---:|
| initial surface fit rms | 9.07e-3 |
| initial equation residual rms | 9.28e-2 |
| initial equation residual max | 3.36e-1 |
| refined equation residual rms | 1.96e-5 |
| refined equation residual max | 6.30e-5 |
| reduction factor | ~4.7e3 |
| least-squares evals | 34 |
| runtime | ~7 s |
| r range after refinement | 0.0250 .. 0.2741 |
| fixed r00 | 0.0954 |

The equation residual is the invariant-torus condition itself: at a true flux
surface it is zero in the ideal limit.

## What this proves

- The invariance equation can be evaluated on our existing mgrid field.
- A Newton/least-squares refinement can turn a traced approximate surface into
  a surface satisfying the invariance equation to ~1e-5 in a few seconds.
- The concept is viable enough to continue.

## Limitations (important)

1. **Gauge, not flux closure.** The constant mode r00 is held fixed; otherwise
   the equation has the trivial solution r→0. A real solver must use a
   flux/volume/minor-radius closure as torux does.
2. **Geometric angle formulation.** This is equivalent to the torux equation
   but not the same parameterization; iota is not solved for here.
3. **Single surface, one current vector.** No continuation, no resonance guard,
   no no-surface certificate.
4. **Initial guess from tracing.** The prototype still depends on the traced
   field line; no near-axis or design-surface initialization yet.
5. **Field period convention.** Prototype used `full_torus=True`; production DB
   used `full_torus=False`; the integration must reconcile this.
6. **No independent leak metric yet.** The equation residual is the solver's
   own check; a separate |B·n|/|B| evaluator is the next validation step.

## Next steps

1. Add flux/volume closure and remove the fixed-r00 gauge.
2. Compute |B·n|/|B| on a half-shifted grid as an independent check.
3. Test the standard current and 2–3 low-epsilon current vectors.
4. Add continuation in dr from the axis and a simple residual threshold.
5. Only then consider integrating as an optional target-surface backend.
