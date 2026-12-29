# Synthesize only the line and intermediate RAMs. No FPGA download.
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot\..\..\..").Path
$gw=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\IDE\bin\gw_sh.exe'
foreach ($p in 1..4) {
    $work=Join-Path $root "work\owlet_eval\p$p"
    New-Item -ItemType Directory -Path $work -Force | Out-Null
    Push-Location $work
    try {
        "``define TILE_PAGES $p" | Set-Content -Encoding Ascii pages.sv
        $start=Get-Date
        & $gw "$PSScriptRoot\probe.tcl" *> synthesis.log
        $xml='impl\gwsynthesis\stripe_memory_syn_rsc.xml'
        if ($LASTEXITCODE -or !(Test-Path $xml) -or (Get-Item $xml).LastWriteTime -lt $start) {
            Get-Content synthesis.log -Tail 12
            throw "Synthesis failed for $p pages"
        }
        $r=[xml](Get-Content $xml -Raw)
        $count=[int]($r.Module.T_Bsram -split '\(')[0]
        Write-Host "tile=$($p*8) KiB line=8 KiB BSRAM=$count"
        if ($count -ne (4+4*$p)) { throw 'Unexpected RAM mapping' }
    } finally { Pop-Location }
}
