param([switch]$CheckOnly, [switch]$Sdram, [switch]$Npu, [switch]$Npu32,
      [switch]$Yolo, [switch]$Silu, [switch]$EarlyWrite, [switch]$RouteReg,
      [switch]$PostOverlap, [switch]$SameUpper,
      [ValidateSet('pool','dw5','lut','mul','full')][string]$P1,
      [ValidateSet('timing','dense','reuse','full','full_timed','full_pipe','p0','p1','p2','p3','p4','p5','p6')][string]$P2)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
if ($P2) { $P1='full' }
if ($P1) { $SameUpper=$true }
if ($SameUpper) { $PostOverlap=$true }
if ($PostOverlap) { $RouteReg=$true }
if ($RouteReg) { $EarlyWrite=$true }
if ($EarlyWrite) { $Silu=$true }
if ($Silu) { $Yolo=$true; $Npu32=$true }
if ($Npu32 -or $Yolo) { $Npu=$true }
if ($Npu) { $Sdram=$true }
$variant=if ($Npu32) {'npu32'} elseif ($Npu) {'npu'} elseif ($Sdram) {'sdram'} else {'xip'}
if ($Yolo) { $variant=if ($Npu32) {'yolo32'} else {'yolo'} }
if ($Silu) { $variant='silu' }
if ($EarlyWrite) { $variant='early' }
if ($RouteReg) { $variant='route_reg' }
if ($PostOverlap) { $variant='post_overlap' }
if ($SameUpper) { $variant='same_upper' }
if ($P1) { $variant='p1_'+$P1.ToLowerInvariant() }
if ($P2) { $variant='p2_'+$P2.ToLowerInvariant() }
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
    & "$PSScriptRoot\build.cmd" boot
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
if ($P2 -in 'p3','p4','p5','p6' -and (Select-String -Path "$dir\build.log" -Pattern 'EX1998.*[\\/]rtl[\\/]npu[\\/]')) {
    throw 'Undriven TinyNPU signal in stream build. Check configuration file order.'
}
if (!(Test-Path "$base.fs") -or (Select-String -Path "$dir\build.log" -Pattern '^ERROR|EX3988')) {
    throw 'Missing bitstream or invalid ROM initialization'
}
$pins=Get-Content "$base.rpt.txt" -Raw
if ($P2 -in 'p5','p6') {
    # Compare the full SoC against the preceding post-route build.
    if ($P2 -eq 'p6') {
        $previous = 'p5'
        $budget = [ordered]@{Logic=19250; Register=6890; CLS=10097; BSRAM=46; '--SSRAM(RAM16)'=79; DSP=18.75}
    } else {
        $previous = 'p4'
        $budget = [ordered]@{Logic=19536; Register=7054; CLS=10179; BSRAM=46; '--SSRAM(RAM16)'=80; DSP=20}
    }
    foreach ($unit in $budget.Keys) {
        $pattern = '(?m)^\s*' + [regex]::Escape($unit) + '\s*\|\s*([0-9.]+)'
        $match = [regex]::Match($pins, $pattern)
        if (!$match.Success) { throw "Missing $P2 $unit count" }
        $used = [double]::Parse($match.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture)
        if ($used -gt $budget[$unit]) { throw "$P2 $unit exceeds $previous budget ($used > $($budget[$unit]))" }
        Write-Host "$unit $used <= $($budget[$unit])"
    }
}
if ($Npu) {
    $resource=Get-Content "$dir\impl\gwsynthesis\tangnano20k_${variant}_syn_rsc.xml" -Raw
    $lanes=if ($Npu32) {32} else {16}
    if ($resource -notmatch ('<SubModule name="u_mac"[^>]* MULT9X9="{0}"' -f $lanes)) {
        throw "NPU requires $lanes MULT9X9 instances. Check synthesis_defines.sv file order."
    }
    # The asymmetric 16-PADD9 / 32-MULT9X9 mapping failed the hardware
    # identity test. Only accept the matched array exercised on the board.
    if ($resource -notmatch ('<SubModule name="u_mac"[^>]* PADD9="{0}"' -f $lanes)) {
        throw "Expected $lanes PADD9 instances in the NPU array. Check input selection."
    }
    Write-Host "Verified $lanes PADD9 and $lanes MULT9X9 instances in u_mac"
    if ($P2 -in 'p1','p2','p3','p4','p5','p6') {
        foreach ($unit in 'u_bl4','u_dma','u_xip') {
            if ($resource -notmatch ('<SubModule name="{0}"' -f $unit)) {
                throw "$P2 build missing $unit in synthesis report"
            }
        }
        if ($P2 -in 'p2','p3','p4','p5','p6' -and $resource -notmatch '<SubModule name="u_window"') {
            throw "$P2 build missing window engine"
        }
        if ($P2 -in 'p4','p5','p6' -and $resource -notmatch '<SubModule name="u_dense_rows"') {
            throw "$P2 build missing DENSE3 line buffer"
        }
        Write-Host 'Verified BL4 SDRAM, queued DMA and Flash XIP'
    }
}
$n=0
foreach ($path in 'tangnano20k.cst','flash.cst') {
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
if ($n -ne 21) {throw "Expected 21 pin assignments, got $n"}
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
Write-Host "Verified $n pins, setup and hold. $base.fs"
Select-String -Path "$dir\build.log" -Pattern 'PR1014' | ForEach-Object {Write-Warning $_.Line}
