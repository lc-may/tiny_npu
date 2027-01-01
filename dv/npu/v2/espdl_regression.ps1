# Replay the five baseline groups or the six P2 groups. FPGA writes are volatile.
[CmdletBinding()]
param(
    [ValidatePattern('^COM[0-9]+$')][string]$Port='COM27',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag=(Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateRange(1,16)][int]$Jobs=2,
    [switch]$P2,
    [switch]$ResumeAfterDV,
    [switch]$DVOnly
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$groups=@('v2_ed_q224','v2_ed_qsmall','v2_ed_qocr','v2_ed_q416','v2_ed_qlarge')
$rejected='v2_ed_unsupported'
$options=@()
if ($P2) {
    $options=@('--p2')
    if (Test-Path -LiteralPath "$root/work/p1/v2_opt_q224/plan.json") {
        $groups=@('v2_opt_q224','v2_opt_qsmall','v2_opt_qocr','v2_opt_q416','v2_opt_qlarge')
        $rejected='v2_opt_unsupported'
        if (Test-Path -LiteralPath "$root/work/p1/v2_opt_320/plan.json") {
            $groups+='v2_opt_320'
        } else {
            $groups+='v2_ed_q320'
        }
    } else {
        # Fresh workspaces built by dv.npu.v2.espdl --all use the v2_ed_* names.
        $groups+='v2_ed_q320'
        if (!$DVOnly) {
            foreach ($group in $groups) {
                if (Test-Path -LiteralPath "$root/evaluation/npu/v2/reports/$group.csv") {
                    throw "P2 would overwrite $group.csv. Stage separate v2_opt_* groups for this workspace."
                }
            }
        }
    }
}
$allGroups=$groups+@($rejected)
Push-Location $root
try {
    foreach ($name in $groups) {
        if (!(Test-Path -LiteralPath "work/p1/$name/plan.json")) {
            throw "Missing ESP-DL plan for $name"
        }
    }
    if (!(Test-Path -LiteralPath "work/p1/$rejected/conversion.json")) {
        throw "Missing conversion records for $rejected"
    }
    if (!$ResumeAfterDV) {
        & wsl.exe -d Ubuntu2204 -- env "TN_SIM_JOBS=$Jobs" bash dv/npu/v2/run.sh @groups
        if ($LASTEXITCODE) {throw 'C model or BL4 DV failed'}
    }
    foreach ($name in $groups) {
        if (!(Test-Path -LiteralPath "work/p1/$name/simulated.json")) {
            throw "Missing C/DV record for $name"
        }
    }
    & wsl.exe -d Ubuntu2204 -- python3 -B -m evaluation.npu.v2.espdl.compare @options --audit-only --suites @allGroups
    if ($LASTEXITCODE) {throw 'ESP-DL package audit failed'}
    if (!$DVOnly) {
        & "$PSScriptRoot/compact_regression.ps1" -Suites $groups -ResumeAfterDV -Port $Port -RunTag $RunTag
        & wsl.exe -d Ubuntu2204 -- python3 -B -m evaluation.npu.v2.espdl.compare @options --require-complete --suites @allGroups
        if ($LASTEXITCODE) {throw 'Incomplete ESP-DL board verification'}
    }
} finally {
    Pop-Location
}
