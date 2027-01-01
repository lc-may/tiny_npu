# Run only against explicitly staged packets. The board loader checks the
# simulation signature for each suite before it programs volatile SRAM.
[CmdletBinding()]
param(
    [ValidatePattern('^COM[0-9]+$')][string]$Port='COM27',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag=(Get-Date -Format 'yyyyMMdd-HHmmss'),
    [switch]$ResumeAfterDV,
    [switch]$Rebuild,
    [switch]$Finalize,
    [ValidateRange(0,3600)][int]$WaitForDeviceSeconds=0,
    [ValidateRange(1,16)][int]$Jobs=2,
    [string[]]$Suites=@('v2_ring','v2_add16','v2_exact','v2_slim_full','v2_q31',
        'v2_slim_pruned','v2_slim_extras','v2_slim_math','v2_slim_avg','v2_slim_bench','v2_slim_yolo')
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Push-Location $root
try {
    foreach ($suite in $Suites) {
        if ($suite -notmatch '^v2_[a-zA-Z0-9_-]+$' -or !(Test-Path -LiteralPath "work/p1/$suite/plan.json")) {
            throw "Missing staged plan for $suite"
        }
        if (Test-Path -LiteralPath "work/p1/$suite/board-npu_v2-$RunTag") {
            throw "Run tag already used for $suite"
        }
    }
    if (!$ResumeAfterDV) {
        & wsl.exe -d Ubuntu2204 -- env "TN_SIM_JOBS=$Jobs" bash dv/npu/v2/run.sh @Suites
        if ($LASTEXITCODE) {throw 'C model or BL4 DV failed'}
    }
    if ($Rebuild) {& "$root/sdk/fpga-build.ps1" -Npu -NpuVersion 2}
    & "$root/sdk/fpga-build.ps1" -CheckOnly -Npu -NpuVersion 2
    if ($WaitForDeviceSeconds) {
        $programmer=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\Programmer\bin\programmer_cli.exe'
        $deadline=(Get-Date).AddSeconds($WaitForDeviceSeconds)
        $found=$false
        do {
            if ([IO.Ports.SerialPort]::GetPortNames() -contains $Port) {
                $devices=& $programmer --scan
                $found=!$LASTEXITCODE -and (($devices -join ' ') -match '0x0000081B') -and
                       (($devices -join ' ') -match '\b1 device\(s\) found')
                if ($found) {break}
            }
            Start-Sleep -Seconds 3
        } while ((Get-Date) -lt $deadline)
        if (!$found) {throw "No single GW2AR-18C on JTAG with UART $Port"}
    }
    foreach ($suite in $Suites) {
        $repeat=if ($suite -in 'v2_slim_bench','v2_slim_pruned') {3} else {1}
        & "$PSScriptRoot/regression.ps1" -Suite $suite -ResumeAfterDV -Port $Port -RunTag $RunTag -Repeat $repeat
    }
    if ($Finalize) {
        & wsl.exe -d Ubuntu2204 -- bash dv/npu/v2/compact_audit.sh $RunTag
        if ($LASTEXITCODE) {throw 'Model or board audit failed'}
    }
} finally {
    Pop-Location
}
