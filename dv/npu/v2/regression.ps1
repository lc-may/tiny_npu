# Execute one staged work/p1/<Suite> plan. This changes FPGA SRAM and SDRAM only.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Suite,
    [ValidatePattern('^COM[0-9]+$')][string]$Port='COM27',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag=(Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateRange(1,100)][int]$Repeat=1,
    [switch]$Rebuild,
    [switch]$ResumeAfterDV
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Push-Location $root
try {
    if (!$ResumeAfterDV) {
        & wsl.exe -d Ubuntu2204 -- bash dv/npu/v2/run.sh $Suite
        if ($LASTEXITCODE) {throw 'C Model or BL4 DV failed'}
    }
    if ($Rebuild) {& "$root\sdk\fpga-build.ps1" -Npu -NpuVersion 2}
    & "$root\sdk\yolo-board.ps1" -Npu -NpuVersion 2 -Suite $Suite -Port $Port -RunTag $RunTag -Repeat $Repeat
    & wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.suite audit $Suite --tag $RunTag
    if ($LASTEXITCODE) {throw 'Three-way audit failed'}
    Write-Host "Report: evaluation/npu/v2/reports/$Suite.csv"
} finally {
    Pop-Location
}
