# Replay the five executable groups. FPGA writes are to SRAM and SDRAM only.
[CmdletBinding()]
param(
    [ValidatePattern('^COM[0-9]+$')][string]$Port='COM27',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag=(Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateRange(1,16)][int]$Jobs=2,
    [switch]$ResumeAfterDV,
    [switch]$DVOnly
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$groups=@('v2_ed_q224','v2_ed_qsmall','v2_ed_qocr','v2_ed_q416','v2_ed_qlarge')
$allGroups=$groups+@('v2_ed_unsupported')
Push-Location $root
try {
    if (!$ResumeAfterDV) {
        & wsl.exe -d Ubuntu2204 -- env "TN_SIM_JOBS=$Jobs" bash dv/npu/v2/run.sh @groups
        if ($LASTEXITCODE) {throw 'C model or BL4 DV failed'}
    }
    foreach ($name in $groups) {
        if (!(Test-Path -LiteralPath "work/p1/$name/simulated.json")) {
            throw "Missing C/DV record for $name"
        }
    }
    & wsl.exe -d Ubuntu2204 -- python3 -B -m evaluation.npu.v2.espdl.compare --suites @allGroups
    if ($LASTEXITCODE) {throw 'ESP-DL package audit failed'}
    if (!$DVOnly) {
        & "$PSScriptRoot/compact_regression.ps1" -Suites $groups -ResumeAfterDV -Port $Port -RunTag $RunTag
        & wsl.exe -d Ubuntu2204 -- python3 -B -m evaluation.npu.v2.espdl.compare --require-complete --suites @allGroups
        if ($LASTEXITCODE) {throw 'Incomplete ESP-DL board verification'}
    }
} finally {
    Pop-Location
}
