# Execute the prepared U55 model suites on a temporarily configured Tang Nano 20K.
param(
    [ValidateSet('all','vision','kws-host','kws-hybrid')][string]$Suite='all',
    [string]$Port='COM27',
    [ValidateRange(1,100)][int]$Repeat=2,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag='u55-sdk-app',
    [switch]$Slow
)

$ErrorActionPreference='Stop'
$sdk=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$root=Split-Path $sdk
$suiteNames=@{
    'vision'='u55_public_classifiers'
    'kws-host'='u55_kws'
    'kws-hybrid'='u55_kws_hybrid'
}
$selected=if ($Suite -eq 'all') { @('vision','kws-host','kws-hybrid') } else { @($Suite) }

# Check every requested model plan before configuring the board.
foreach ($key in $selected) {
    $plan=Join-Path $root ("work\p1\"+$suiteNames[$key]+"\plan.json")
    if (!(Test-Path -LiteralPath $plan -PathType Leaf)) {
        throw "Missing prepared suite plan: $plan"
    }
}

foreach ($key in $selected) {
    Write-Host "U55 model suite $key, port $Port, run tag $RunTag"
    & (Join-Path $sdk 'yolo-board.ps1') -P2 full_pipe -Suite $suiteNames[$key] `
        -Firmware u55_models -Port $Port -Repeat $Repeat -RunTag $RunTag -Slow:$Slow
}
