# EDGEGUARD Phase 2 — Full-Trajectory Feasibility Sweep

**Date:** 2026-12-11 23:47  
**Scene:** `robots/so101/parallel_jaw_scene.xml`  
**Elapsed:** 2.7 s  

## Sweep design space

| Variable | Values |
|----------|--------|
| Cube forward reach x (m) | [0.12, 0.16, 0.2, 0.24, 0.26, 0.28, 0.3, 0.32, 0.34] |
| Cube lateral offset y (m) | [-0.04, 0.0, 0.04] |
| Cube height z (m) | [0.22, 0.25, 0.28] |
| Lift height (m) | [0.03, 0.06, 0.1] |
| Total candidates | 243 |

## Acceptance criteria (non-negotiable)

- Minimum joint-limit margin: 5.0 deg
- Max actuator effort ratio (|Tg|/forcerange): 0.9
- Lift threshold: cube must rise >= 0.02 m
- Contact: >= 1 jaw-cube contact points

## Results

- Feasible candidates: 0 / 243
- Infeasible: 243 / 243

### No feasible configuration found

No candidate satisfied all acceptance criteria. Grasp and lift remain mutually exclusive across the swept design space. Recommend NO-GO for SO-101 and proceed to Phase 4 (alternative robot evaluation).

## Heatmap

See `tools/scripts/feasibility_heatmap.txt` for the per-(x,z) best-lift heatmap.

## Machine-readable results

See `tools/scripts/feasibility_sweep_report.json` for full per-candidate data.
