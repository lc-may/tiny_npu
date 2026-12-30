# SRAM-only test. Changes the running FPGA and overwrites SDRAM.
param([string]$Port='COM27',[switch]$Slow,[switch]$Mac16,[switch]$Silu,[switch]$EarlyWrite,
      [switch]$RouteReg,[switch]$PostOverlap,[switch]$SameUpper,[switch]$ProfileOps,
      [ValidateSet('offset','native','resnet8','mbv2')][string]$Classifier,
      [ValidateSet('pool','dw5','lut','mul','full')][string]$P1,
      [ValidateSet('timing','dense','reuse','full','full_timed','full_pipe','p0','p1','p2','p3','p4','p5','p6')][string]$P2,
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Suite,
      [ValidateRange(1,100)][int]$Repeat=1,
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag,
      [ValidateSet('yolotest','u55_models')][string]$Firmware='yolotest')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$dir="$root\work\ped"
$buildFlags=@{}
if ($P2) {
    $P1='full'
    $buildFlags['P2']=$P2
}
if ($P1) {
    $SameUpper=$true
    $buildFlags['P1']=$P1
}
if ($Suite -and (!$P1 -or $Classifier -or $ProfileOps)) { throw 'Suite requires a P1 build without Classifier or ProfileOps' }
if ($SameUpper) { $PostOverlap=$true }
if ($Suite) {
    $dir="$root\work\p1\$Suite"
    $plan=Get-Content -LiteralPath "$dir\plan.json" -Raw | ConvertFrom-Json
} elseif ($Classifier) {
    if (!$PostOverlap -or $ProfileOps -or ($Classifier -ne 'offset' -and !$SameUpper)) {
        throw 'Use -PostOverlap -Classifier offset or -SameUpper -Classifier native/mbv2/resnet8, without -ProfileOps'
    }
    $dir="$root\work\step05"
    $plan=Get-Content -LiteralPath "$dir\$Classifier.json" -Raw | ConvertFrom-Json
} else {
    $plan=Get-Content -LiteralPath "$dir\plan.json" -Raw | ConvertFrom-Json
}
if ($plan.target -eq 'p2_p6' -and $P2 -ne 'p6') { throw 'P6 package requires -P2 p6' }
if ($plan.target -eq 'p2_p5' -and $P2 -notin 'p5','p6') { throw 'P5 package requires -P2 p5 or p6' }
if ($plan.target -eq 'p2_p4' -and $P2 -notin 'p4','p5','p6') { throw 'Dense-row package requires -P2 p4, p5 or p6' }
if ($plan.target -eq 'p2_p3' -and $P2 -ne 'p3') { throw 'Stream package requires -P2 p3' }
if ($plan.target -eq 'p2_p2' -and $P2 -notin 'p2','p3','p4') { throw 'Window package requires -P2 p2, p3 or p4' }
if (($plan.cases | Where-Object { $_.hybrid }) -and $P2 -notin @('full_pipe','p0','p1','p2','p3','p4')) {
    throw 'Hybrid plan requires -P2 full_pipe, p0, p1, p2, p3 or p4 and the current SDK runtime'
}
$variant=if ($Mac16) {'yolo'} else {'yolo32'}
$modes=@('base','ped')
if ($PostOverlap) { $RouteReg=$true }
if ($RouteReg) { $EarlyWrite=$true }
if ($EarlyWrite) { $Silu=$true }
if ($Silu) {
    if ($Mac16) { throw 'SiLU build requires MAC32' }
    if (!$Suite -and !$Classifier -and !$plan.models.silu) { throw 'Run prepare_ped.py to generate the SiLU plan first' }
    $variant=if ($RouteReg) {'route_reg'} elseif ($EarlyWrite) {'early'} else {'silu'}
    $modes=@('ped','silu')
}
if ($PostOverlap) { $variant='post_overlap' }
if ($SameUpper) { $variant='same_upper' }
if ($P1) { $variant='p1_'+$P1.ToLowerInvariant() }
if ($P2) { $variant='p2_'+$P2.ToLowerInvariant() }
if ($ProfileOps) {
    if (!$Silu -or !$RunTag) { throw 'ProfileOps requires a SiLU-capable build and RunTag' }
    $modes=@('profile','silu')
}
$out="$dir\board-$variant"
if ($Classifier) { $out+="-$Classifier" }
if ($RunTag) { $out+="-$RunTag" }
New-Item -ItemType Directory -Force -Path $out | Out-Null
$pr=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\Programmer\bin\programmer_cli.exe'
$fs="$root\fpga\$variant\impl\pnr\tangnano20k_$variant.fs"
& "$PSScriptRoot\fpga-build.ps1" -CheckOnly -Yolo -Npu32:(!$Mac16) -Silu:$Silu -EarlyWrite:$EarlyWrite -RouteReg:$RouteReg -PostOverlap:$PostOverlap -SameUpper:$SameUpper @buildFlags
& "$PSScriptRoot\build.cmd" "out/$Firmware.frame"
if ($LASTEXITCODE) {throw "SDK build failed"}
$frame=[IO.File]::ReadAllBytes("$PSScriptRoot\out\$Firmware.frame")
$uart=[IO.Ports.SerialPort]::new($Port,115200,'None',8,'One')
# A full 3.5 MiB classifier is CRC-checked by the 27 MHz CPU after upload.
$uart.ReadTimeout=if ($Suite -or $Classifier -eq 'mbv2') {30000} else {10000}
$uart.WriteTimeout=20000
$uart.ReadBufferSize=65536
$log="$out\uart.log"
[IO.File]::WriteAllText($log,'')
function Save-BoardLine([string]$line) {
    Write-Host $line
    [IO.File]::AppendAllText($log, $line+[Environment]::NewLine)
}
function Send-Number([uint32]$n) {
    $b=[BitConverter]::GetBytes($n)
    $uart.Write($b,0,4)
}
function Read-Block([int]$len) {
    $b=[byte[]]::new($len)
    $i=0
    while ($i -lt $len) { $i+=$uart.Read($b,$i,$len-$i) }
    return ,$b
}
function Read-Number { return [BitConverter]::ToUInt32((Read-Block 4),0) }
function Assert-Reply([char]$expected) {
    $reply=$uart.ReadByte()
    if ($reply -ne [int]$expected) {throw "Expected $expected, received $reply"}
}
function Invoke-MemoryPacket([string]$mode,$part) {
    $attempts=1
    if ($mode -eq 'W') {
        $b=[IO.File]::ReadAllBytes("$dir\$($part.file)")
        if ($b.Length -ne $part.length) {throw "Stale manifest for $($part.file)"}
        $attempts=3
    }
    for ($attempt=1; $attempt -le $attempts; $attempt++) {
        $uart.Write($mode)
        Send-Number $part.offset
        Send-Number $part.length
        if ($mode -eq 'W') {
            Assert-Reply 'A'
            for ($i=0;$i -lt $b.Length;$i+=8192) {
                $uart.Write($b,$i,[Math]::Min(8192,$b.Length-$i))
            }
        }
        $got=Read-Number
        if ($got -eq $part.crc) {
            Save-BoardLine ('{0} {1} addr=0x{2:X8} bytes={3} crc={4:X8} PASS' -f $mode,$part.file,(0x30000000+$part.offset),$part.length,$got)
            return
        }
        # A complete bad-CRC write has returned to the packet boundary.
        # The same payload and address can be sent again before any NPU run.
        if ($attempt -lt $attempts) {
            Save-BoardLine ('W {0} CRC mismatch expected={1:X8} actual={2:X8} retry={3}' -f $part.file,$part.crc,$got,$attempt)
        }
    }
    throw "CRC mismatch $($part.file) expected=$($part.crc) actual=$got"
}
function Invoke-Detector($pic,[string]$mode,[int]$trial) {
    $profile=$mode -eq 'profile'
    $model=if ($Suite) { $pic } elseif ($Classifier) { $plan } elseif ($profile) { $plan.models.silu } else { $plan.models.$mode }
    Invoke-MemoryPacket 'W' $model.cmd
    $stem="$($pic.name)-$mode"
    if ($trial -gt 1) { $stem+="-r$trial" }
    if ($profile) {
        $uart.Write('P')
        Send-Number $model.count
        for ($i=0; $i -lt $model.count; $i++) {
            $idx=Read-Number; $cycles=Read-Number; $fetch=Read-Number; $exec=Read-Number
            $reads=Read-Number; $writes=Read-Number
            if ($idx -ne $i -or $cycles -ne 1+$fetch+$exec) { throw "Profile mismatch $stem $i" }
            Save-BoardLine "$stem index=$i cycles=$cycles fetch=$fetch exec=$exec reads=$reads writes=$writes"
        }
        Read-Heads $pic $model $stem
        return
    }
    if ($model.hybrid) {
        $uart.Write('H')
        Send-Number $model.cmd.length
        $stats=[ordered]@{}
        foreach ($field in 'rc','stages_completed','stage_index','npu_commands','cpu_stages','npu_status','cycles','fetch','exec','reads','writes','hz','cpu_kernel_ticks','cpu_ticks') {
            $stats[$field]=Read-Number
        }
        $line=($stats.Keys | ForEach-Object {"$_=$($stats[$_])"}) -join ' '
        Save-BoardLine "$stem $line"
        $expectedHz=if ($model.npu_count) {54000000} else {0}
        $expectedStatus=if ($model.npu_count) {2} else {0}
        if ($stats.rc -ne 0 -or $stats.stages_completed -ne $model.stage_count -or
            $stats.stage_index+1 -ne $model.stage_count -or $stats.npu_commands -ne $model.npu_count -or
            $stats.cpu_stages -ne $model.cpu_count -or $stats.hz -ne $expectedHz -or
            $stats.npu_status -ne $expectedStatus -or $stats.cycles -ne $stats.fetch+$stats.exec+$stats.npu_commands) {
            throw 'Hybrid runtime failed'
        }
        Read-Heads $pic $model $stem
        $stats | ConvertTo-Json | Set-Content -Encoding Ascii "$out\$stem.json"
        return
    }
    if ($model.tile) {
        $uart.Write('T')
        Send-Number $model.tile.h
        Send-Number $model.tile.w
    } else {
        $uart.Write('R')
        Send-Number $model.count
    }
    $stats=[ordered]@{}
    foreach ($field in 'rc','status','index','cycles','fetch','exec','reads','writes','hz','cpu_ticks') {
        $stats[$field]=Read-Number
    }
    $line=($stats.Keys | ForEach-Object {"$_=$($stats[$_])"}) -join ' '
    Save-BoardLine "$stem $line"
    if ($stats.rc -ne 0 -or $stats.status -ne 2 -or $stats.index+1 -ne $model.count -or
        $stats.hz -ne 54000000 -or $stats.cycles -ne $stats.fetch+$stats.exec+$model.count) {
        throw "NPU run failed"
    }
    if (($null -ne $model.read_words -and $stats.reads -ne $model.read_words) -or
        ($null -ne $model.write_words -and $stats.writes -ne $model.write_words)) {
        throw "DMA mismatch for $stem, expected reads=$($model.read_words) writes=$($model.write_words)"
    }
    Read-Heads $pic $model $stem
    $stats | ConvertTo-Json | Set-Content -Encoding Ascii "$out\$stem.json"
}
function Read-Heads($pic,$model,[string]$stem) {
    [byte[]]$raw=@()
    foreach ($h in $model.heads) {
        # Bound each reply on the USB serial bridge. Assemble in SDRAM order
        # and compare all bytes against the reference below.
        for ($offset=0; $offset -lt $h.bytes; $offset+=$size) {
            $size=[Math]::Min(2048,[int]($h.bytes-$offset))
            $uart.Write('D')
            Send-Number ($h.address-0x30000000+$offset)
            Send-Number $size
            $block=Read-Block $size
            $crc=Read-Number
            $raw+=$block
            Save-BoardLine ('head stride={0} bytes={1} crc={2:X8}' -f $h.stride,$size,$crc)
        }
    }
    [IO.File]::WriteAllBytes("$out\$stem.raw",$raw)
    $ref=[IO.File]::ReadAllBytes("$dir\$($pic.name).gold")
    if (![Linq.Enumerable]::SequenceEqual([byte[]]$ref,[byte[]]$raw)) {
        throw "Head data differs from scalar reference for $stem"
    }
    Save-BoardLine "$stem matched=$($raw.Length) bytes PASS"
    if (!$Classifier -and !$Suite) { Invoke-MemoryPacket 'C' $pic.image }
}
try {
    $uart.Open()
    $uart.DiscardInBuffer()
    $scan=& $pr --scan
    if ($LASTEXITCODE -or ($scan -join ' ') -notmatch '0x0000081B' -or
        ($scan -join ' ') -notmatch '\b1 device\(s\) found') { throw 'Check JTAG chain' }
    & $pr -d GW2AR-18C -r 17 --freq 2.5MHz --fsFile $fs | Where-Object { $_ -match '\S' -and $_ -notmatch '%' }
    if ($LASTEXITCODE) { throw 'FPGA SRAM programming failed' }
    Start-Sleep -Milliseconds 400
    $banner=$uart.ReadExisting()
    Save-BoardLine "$Port SRAM $variant BOOT=$($banner.Contains('BOOT'))"
    Save-BoardLine "fs_sha256=$((Get-FileHash -LiteralPath $fs -Algorithm SHA256).Hash) repeat=$Repeat"
    $firmwareHash=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($frame)).Replace('-','').ToLowerInvariant()
    Save-BoardLine "firmware_sha256=$firmwareHash"
    if ($Firmware -ne 'yolotest') { Save-BoardLine "firmware_target=$Firmware" }
    $uart.Write($frame,0,16)
    Assert-Reply 'A'
    $uart.Write($frame,16,$frame.Length-16)
    Assert-Reply 'K'
    if ($uart.ReadLine().Trim() -ne 'YOLO1') {throw 'Wrong loader'}
    if ($Slow) { $uart.Write('S') }
    else {
        $uart.Write('F')
        Start-Sleep -Milliseconds 35
        $uart.BaudRate=500000
    }
    Assert-Reply 'Y'
    Save-BoardLine "YOLO1 baud=$($uart.BaudRate) device=GW2AR-18C"
    if ($plan.params) { Invoke-MemoryPacket 'W' $plan.params }
    if ($plan.params2) { Invoke-MemoryPacket 'W' $plan.params2 }
    foreach ($pic in $plan.cases) {
        if ($Suite) {
            if ($pic.params) { Invoke-MemoryPacket 'W' $pic.params }
            if ($pic.params2) { Invoke-MemoryPacket 'W' $pic.params2 }
            if ($pic.rhs) { Invoke-MemoryPacket 'W' $pic.rhs }
            for ($trial=1; $trial -le $Repeat; $trial++) {
                Invoke-MemoryPacket 'W' $pic.image
                Invoke-Detector $pic 'npu' $trial
            }
            continue
        }
        if ($Classifier) {
            # Classifiers reuse slot A. Reload each input before submitting its list.
            for ($trial=1; $trial -le $Repeat; $trial++) {
                Invoke-MemoryPacket 'W' $pic.image
                Invoke-Detector $pic $Classifier $trial
            }
            continue
        }
        Invoke-MemoryPacket 'W' $pic.png
        Invoke-MemoryPacket 'W' $pic.image
        # Alternate the order of the paired runs for each input.
        for ($trial=1; $trial -le $Repeat; $trial++) {
            $first=($trial-1)%2
            Invoke-Detector $pic $modes[$first] $trial
            Invoke-Detector $pic $modes[1-$first] $trial
        }
    }
    if (!$Classifier -and !$Suite) { foreach ($pic in $plan.cases) {Invoke-MemoryPacket 'C' $pic.png} }
    $uart.Write('Q')
    Start-Sleep -Milliseconds 35
    $uart.BaudRate=115200
    $rtos=$uart.ReadLine().Trim()
    if (!$rtos.Contains('FreeRTOS') -or $uart.ReadLine().Trim() -ne 'tick') {
        throw "Missing FreeRTOS heartbeat"
    }
    Save-BoardLine "$rtos tick PASS"
} finally {
    $uart.Dispose()
}
