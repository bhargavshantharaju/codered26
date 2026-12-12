# EDGEGUARD Competition Rescue — Demo Script
# Runs a Franka Panda grasp+lift demonstration using the Phase 5 grasp planner.
#
# Usage (from project root, in PowerShell):
#   .\.venv\Scripts\Activate.ps1
#   .\run_demo.ps1
#
# Or in one line:
#   . .\.venv\Scripts\Activate.ps1; .\run_demo.ps1

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$projectRoot = Resolve-Path $scriptDir

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "  EDGEGUARD — Franka Panda Grasp+Lift Demo" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

# Verify venv is activated
if (-not ($env:VIRTUAL_ENV -or $env:CONDA_DEFAULT_ENV)) {
    Write-Host "Activating virtual environment..." -ForegroundColor Yellow
    & "$projectRoot\.venv\Scripts\Activate.ps1"
}

# Change to project root
Set-Location $projectRoot

Write-Host "Project root: $projectRoot" -ForegroundColor Gray
Write-Host ""

# Step 1: Run the feasibility lookup (validates grasp+lift on known positions)
Write-Host "[1/3] Running Franka Panda feasibility lookup..." -ForegroundColor Green
python -m simulation.feasibility_lookup
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Feasibility lookup failed." -ForegroundColor Red
    exit 1
}
Write-Host ""

# Step 2: Run manipulation validation (20+ seeded trials)
Write-Host "[2/3] Running manipulation validation (20 seeded trials)..." -ForegroundColor Green
python -m tools.scripts.franka_manipulation_validation
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Manipulation validation failed." -ForegroundColor Red
    exit 1
}
Write-Host ""

# Step 3: Run the test suite
Write-Host "[3/3] Running test suite..." -ForegroundColor Green
python -m pytest tests/m1/test_franka_integration.py tests/m1/test_manipulation_validation.py -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Tests failed." -ForegroundColor Red
    exit 1
}
Write-Host ""

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "  DEMO COMPLETE — All checks passed" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Results:"
Write-Host "  - Feasibility lookup: tools/scripts/franka_feasibility_lookup.json"
Write-Host "  - Manipulation validation: evaluation/reports/franka_manipulation_validation.json"
Write-Host ""
