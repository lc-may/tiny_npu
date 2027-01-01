param([switch]$CheckOnly, [switch]$Sdram, [switch]$Npu, [ValidateSet(1,2)][int]$NpuVersion=1)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
if (!$Npu -and $NpuVersion -ne 1) {throw "Specify -Npu with -NpuVersion"}
if ($Npu) { $Sdram=$true }
$variant=if ($Npu -and $NpuVersion -eq 2) {'npu_v2'} elseif ($Npu) {'npu'} elseif ($Sdram) {'sdram'} else {'xip'}
$dir=Join-Path $root "fpga\$variant"
$base="$dir\impl\pnr\tangnano20k_$variant"
$gw=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\IDE\bin\gw_sh.exe'
if (!$CheckOnly) {
    if ($Sdram) {
        Push-Location $root
        try {
            wsl.exe -d Ubuntu2204 -- python3 fpga/prepare_sdram.py
            if ($LASTEXITCODE) { throw 'Cannot stage the Sipeed RTL' }
        } finally { Pop-Location }
    }
    $romTarget=if ($NpuVersion -eq 2) {'out/boot_uart.hex'} else {'boot'}
    & "$PSScriptRoot\build.cmd" $romTarget
    if ($LASTEXITCODE) { throw 'Boot ROM build failed' }
    New-Item -ItemType Directory -Force $dir | Out-Null
    Push-Location $dir
    try {
        $start=Get-Date
        & $gw "../build_$variant.tcl" *> build.log
        if ($LASTEXITCODE -or !(Test-Path "$base.fs") -or
            (Get-Item "$base.fs").LastWriteTime -lt $start) {
            Get-Content build.log -Tail 16
            throw 'Gowin build failed'
        }
    } finally { Pop-Location }
}
if ($Npu -and (Select-String -Path "$dir\build.log" -Pattern 'EX1998.*[\\/]rtl[\\/]npu[\\/]')) {
    throw 'Undriven TinyNPU signal in synthesis report'
}
if (!(Test-Path "$base.fs") -or (Select-String -Path "$dir\build.log" -Pattern '^ERROR|EX3988')) {
    throw 'Missing bitstream or invalid ROM initialization'
}
if ($NpuVersion -eq 2) {
    # Gowin records the selected sources before synthesis. Reject stale builds
    # when checking a cached bitstream, including changes to the ROM and pins.
    $project=Get-Item -LiteralPath "$dir\impl\gwsynthesis\tangnano20k_${variant}.prj"
    $spec=[xml](Get-Content -LiteralPath $project.FullName -Raw)
    $inputs=@($spec.Project.FileList.File | ForEach-Object { $_.path })
    if (!$inputs.Count -or $inputs -notcontains "$root\rtl\npu\v2\frontend\op_dispatch.sv") {
        throw 'Missing v2 frontend in the synthesis project'
    }
    $inputs+=@("$root\sdk\out\boot_uart.hex", "$root\sdk\Makefile", "$root\sdk\include\soc_map.h",
              "$root\sdk\boot\crt0.S", "$root\sdk\boot\main.c", "$root\sdk\boot\link.ld",
              "$root\fpga\build.tcl", "$root\fpga\build_$variant.tcl",
              "$root\fpga\build_npu.tcl", "$root\fpga\tangnano20k.cst", "$root\fpga\tangnano20k.sdc")
    $inputs+=@(Get-ChildItem -LiteralPath "$root\third_party\ibex" -File -Recurse -Filter '*.svh' |
                 ForEach-Object { $_.FullName })
    foreach ($file in $inputs) {
        if ((Get-Item -LiteralPath $file).LastWriteTimeUtc -gt $project.LastWriteTimeUtc) {
            throw "Stale v2 bitstream. Rebuild after editing $file"
        }
    }
}
$pins=Get-Content "$base.rpt.txt" -Raw
if ($Npu) {
    # Full SoC limits from the verified P6 implementation.
    $budget = [ordered]@{Logic=19064; Register=6817; CLS=10028; BSRAM=46; '--SSRAM(RAM16)'=78; DSP=18.75}
    if ($NpuVersion -eq 2) {
        # These are SoC limits. Check u_soc/u_npu separately below.
        $budget = [ordered]@{Logic=20736; Register=15915; CLS=10368; BSRAM=46; '--SSRAM(RAM16)'=128; DSP=24}
    }
    foreach ($unit in $budget.Keys) {
        $pattern = '(?m)^\s*' + [regex]::Escape($unit) + '\s*\|\s*([0-9.]+)'
        $match = [regex]::Match($pins, $pattern)
        if (!$match.Success) { throw "Missing $variant $unit count" }
        $used = [double]::Parse($match.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture)
        if ($used -gt $budget[$unit]) { throw "$variant $unit exceeds resource budget ($used > $($budget[$unit]))" }
        Write-Host "$unit $used <= $($budget[$unit])"
    }
    $resource=Get-Content "$dir\impl\gwsynthesis\tangnano20k_${variant}_syn_rsc.xml" -Raw
    $lanes=32
    if ($resource -notmatch ('<SubModule name="u_mac"[^>]* MULT9X9="{0}"' -f $lanes)) {
        throw "NPU requires $lanes MULT9X9 instances. Check synthesis_defines.sv file order."
    }
    # The asymmetric 16-PADD9 / 32-MULT9X9 mapping failed the hardware
    # identity test. Only accept the matched array exercised on the board.
    if ($resource -notmatch ('<SubModule name="u_mac"[^>]* PADD9="{0}"' -f $lanes)) {
        throw "Expected $lanes PADD9 instances in the NPU array. Check input selection."
    }
    Write-Host "Verified $lanes PADD9 and $lanes MULT9X9 instances in u_mac"
    $units=@('u_bl4','u_dma','u_window','u_dense_rows')
    if ($NpuVersion -eq 1) { $units+='u_xip' }
    elseif ($resource -match '<SubModule name="u_xip"' -or $pins -match '(?m)^flash_') {
        throw 'Unexpected Flash XIP in the v2 UART-only target'
    }
    foreach ($unit in $units) {
        if ($resource -notmatch ('<SubModule name="{0}"' -f $unit)) {
            throw "Missing $unit in synthesis report"
        }
    }
    Write-Host 'Verified BL4 SDRAM, queued DMA, windows and dense rows'
}
$n=0
$constraints=@('tangnano20k.cst')
$expectedPins=15
if ($NpuVersion -ne 2) { $constraints+='flash.cst'; $expectedPins=21 }
foreach ($path in $constraints) {
    foreach ($line in (Get-Content "$root\fpga\$path")) {
        if ($line -match '^IO_LOC\s+"([^"]+)"\s+(\d+);') {
            $name=$Matches[1]
            $pin=$Matches[2]
            $pattern='(?m)^'+[regex]::Escape($name)+'\s*\|\s*-\s*\|\s*'+$pin+'/\d+\s*\|\s*Y\s*\|'
            if ($pins -notmatch $pattern) {throw "Unconfirmed pin: $name on $pin"}
            $n++
        }
    }
}
if ($n -ne $expectedPins) {throw "Expected $expectedPins pin assignments, got $n"}
if ($Sdram) {
    $internal=[regex]::Matches($pins,'(?m)^(O|IO)_sdram_\S+\s+\|\s+-\s+\|\s+p\d+/').Count
    if ($internal -ne 55) { throw "Expected 55 package SDRAM signals, got $internal" }
    Write-Host "Verified $internal internal SDRAM signals"
}
$timing=(Get-Content "${base}_tr_content.html" -Raw) -replace '<[^>]*>',' ' -replace '\s+',' '
if ($Npu) {
    foreach ($pair in @('CLKOUT:54','CLKOUTD:27')) {
        $output,$mhz=$pair.Split(':')
        if ($timing -notmatch "u_pll/rpll_inst/$output\.default_gen_clk $mhz\.000\(MHz\)") {
            throw "Missing clock timing constraint: $output at $mhz MHz"
        }
    }
}
foreach ($kind in 'Setup','Hold') {
    if ($Npu -and $timing -notmatch "u_pll/rpll_inst/CLKOUTD\.default_gen_clk $kind 0\.000 0\b") {
        throw "Check CPU PLL $kind timing report"
    }
    if ($timing -notmatch "clk_27m $kind 0\.000 0\b") {throw "Check $kind timing report"}
    if ($Sdram -and $timing -notmatch "u_pll/rpll_inst/CLKOUT\.default_gen_clk $kind 0\.000 0\b") {
        throw "Check PLL $kind timing report"
    }
}
if ($NpuVersion -eq 2) {
    Push-Location $root
    try {
        # Charge the entire NPU, including RAM16 and all its registers.
        & wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.compact_resources
        if ($LASTEXITCODE) { throw 'NPU v2 storage or routed timing check failed' }
    } finally { Pop-Location }
}
Write-Host "Verified $n pins, setup and hold. $base.fs"
Select-String -Path "$dir\build.log" -Pattern 'PR1014' | ForEach-Object {Write-Warning $_.Line}
