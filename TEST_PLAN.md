# EDGEGUARD — Test Plan

## Scope

Tests live in `tests/`. No implementation code exists yet, so this plan defines
the testing approach for the upcoming implementation phases.

## Test categories

1. **Unit tests** (`tests/`) — pure-Python logic (config, math helpers, data
   validation). Run with `pytest`.
2. **Environment tests** — verify torch imports, CUDA availability, mujoco,
   opencv, fastapi imports in the venv.
3. **Integration tests** — backend orchestration loop, world model train/infer,
   planner output, safety governor validation/recovery.
4. **Simulation tests** — MuJoCo scene loads, robot model steps without error.
5. **Benchmark tests** (`evaluation/benchmarking/`) — world-model training time
   on RTX 5060, planner latency, inference FPS.

## Test execution

```powershell
. .\.venv\Scripts\Activate.ps1
pytest
```

## Coverage target

80%+ for backend Python code once implementation begins (per project standard).

## Status

No tests written yet — implementation has not begun.
