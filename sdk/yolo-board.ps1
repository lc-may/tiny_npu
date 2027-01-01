# SRAM-only test. Changes the running FPGA and overwrites SDRAM.
param([string]$Port='COM27',[switch]$Slow,[switch]$Npu,[switch]$ProfileOps,
      [ValidateSet(1,2)][int]$NpuVersion=1,
      [ValidateSet('offset','native','resnet8','mbv2')][string]$Classifier,
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Suite,
      [ValidateRange(1,100)][int]$Repeat=1,
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunTag,
      [ValidateSet('yolotest','u55_models')][string]$Firmware='yolotest')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$dir="$root\work\ped"
if (!$Npu) { throw 'Specify -Npu to load the current TinyNPU bitstream' }
if ($Suite -and ($Classifier -or $ProfileOps)) { throw 'Suite cannot be combined with Classifier or ProfileOps' }
if ($Classifier -and $ProfileOps) { throw 'Classifier cannot be combined with ProfileOps' }
if ($Suite) {
    $dir="$root\work\p1\$Suite"
    $plan=Get-Content -LiteralPath "$dir\plan.json" -Raw | ConvertFrom-Json
} elseif ($Classifier) {
    $dir="$root\work\step05"
    $plan=Get-Content -LiteralPath "$dir\$Classifier.json" -Raw | ConvertFrom-Json
} else {
    $plan=Get-Content -LiteralPath "$dir\plan.json" -Raw | ConvertFrom-Json
}
$v2=$NpuVersion -eq 2
if ($v2) {
    if (!$Suite -or $plan.target -ne 'tinynpu_v2' -or $plan.abi -ne '0x544e0200' -or !$plan.cases) {throw 'Expected a pure TinyNPU v2 suite'}
    foreach ($c in $plan.cases) {
        if ($c.hybrid -or $c.tile -or $c.words -lt 1 -or $c.words -gt 16384 -or
            $c.cmd.offset -ne 0x750000 -or $c.cmd.length -ne 4*$c.words) {throw "Invalid v2 package $($c.name)"}
    }
}
# Compiled NPU and TNHY plans share the v1 ABI. The other identifiers
# belong to existing board test suites generated outside the compiler.
if (!$v2 -and $plan.target -and $plan.target -notin 'tinynpu_v1','p2_full_pipe','p2_p0','p2_p1','p2_p2','p2_p3','p2_p4','p2_p5','p2_p6','p2_p7') {
    throw "Unknown TinyNPU package target $($plan.target)"
}
if ($plan.target -in 'p2_p5','p2_p6','p2_p7' -and ($plan.cases | Where-Object { $_.hybrid })) {
    throw "Use the TinyNPU v1 compiler with --hybrid to generate a TNHY plan"
}
$firmwareTarget=if ($v2) {'tn2test'} else {$Firmware}
$variant=if ($v2) {'npu_v2'} else {'npu'}
$modes=@('ped','silu')
if (!$Suite -and !$Classifier -and !$plan.models.silu) {
    throw 'Run prepare_ped.py to generate the SiLU plan first'
}
if ($ProfileOps) {
    if (!$RunTag) { throw 'ProfileOps requires a RunTag' }
    $modes=@('profile','silu')
}
$out="$dir\board-$variant"
if ($Classifier) { $out+="-$Classifier" }
if ($RunTag) { $out+="-$RunTag" }
if ($v2) {
    if (!$RunTag -or (Test-Path -LiteralPath $out)) {throw 'Provide an unused -RunTag for each v2 FPGA run'}
    Push-Location $root
    try {
        wsl.exe -d Ubuntu2204 -- python3 -B -m dv.npu.v2.suite preflight $Suite
        if ($LASTEXITCODE) {throw 'Run the v2 C and DV checks on the same package before FPGA submission'}
    } finally { Pop-Location }
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
$pr=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\Programmer\bin\programmer_cli.exe'
$fs="$root\fpga\$variant\impl\pnr\tangnano20k_$variant.fs"
& "$PSScriptRoot\fpga-build.ps1" -CheckOnly -Npu -NpuVersion $NpuVersion
& "$PSScriptRoot\build.cmd" "out/$firmwareTarget.frame"
if ($LASTEXITCODE) {throw "SDK build failed"}
$frame=[IO.File]::ReadAllBytes("$PSScriptRoot\out\$firmwareTarget.frame")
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
function Invoke-MemoryPacket([string]$mode,$part,[switch]$Restore) {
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
    if ($Restore -and $mode -eq 'C') {
        Save-BoardLine "Reloading overwritten constants $($part.file)"
        Invoke-MemoryPacket 'W' $part
        return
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
    if ($v2) {
        $uart.Write('V')
        Send-Number $model.words
    } elseif ($model.tile) {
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
    if ($v2 -and $model.expected_status) {
        if ($stats.rc -ne [uint32]4294967293 -or $stats.status -ne $model.expected_status -or
            $stats.index -ne $model.expected_index -or $stats.hz -ne 54000000 -or
            $stats.reads -ne $model.read_words -or $stats.writes -ne $model.write_words) {
            throw "Unexpected stream error result for $stem"
        }
        if ($model.heads) {Read-Heads $pic $model $stem}
        Save-BoardLine "$stem expected error PASS"
        $stats | ConvertTo-Json | Set-Content -Encoding Ascii "$out\$stem.json"
        return
    }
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
    $scan=& $pr --scan
    if ($LASTEXITCODE -or ($scan -join ' ') -notmatch '0x0000081B' -or
        ($scan -join ' ') -notmatch '\b1 device\(s\) found') { throw 'Check JTAG chain' }
    $uart.Open()
    $uart.DiscardInBuffer()
    & $pr -d GW2AR-18C -r 17 --freq 2.5MHz --fsFile $fs | Where-Object { $_ -match '\S' -and $_ -notmatch '%' }
    if ($LASTEXITCODE) { throw 'FPGA SRAM programming failed' }
    Start-Sleep -Milliseconds 400
    $banner=$uart.ReadExisting()
    Save-BoardLine "$Port SRAM $variant BOOT=$($banner.Contains('BOOT'))"
    Save-BoardLine "fs_sha256=$((Get-FileHash -LiteralPath $fs -Algorithm SHA256).Hash) repeat=$Repeat"
    $firmwareHash=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($frame)).Replace('-','').ToLowerInvariant()
    Save-BoardLine "firmware_sha256=$firmwareHash"
    if ($v2) {Save-BoardLine "simulation_sha256=$((Get-FileHash -LiteralPath "$dir\simulated.json" -Algorithm SHA256).Hash)"}
    if ($firmwareTarget -ne 'yolotest') { Save-BoardLine "firmware_target=$firmwareTarget" }
    $uart.Write($frame,0,16)
    Assert-Reply 'A'
    $uart.Write($frame,16,$frame.Length-16)
    Assert-Reply 'K'
    $protocol=if ($v2) {'TNV2'} else {'YOLO1'}
    if ($uart.ReadLine().Trim() -ne $protocol) {throw 'Wrong loader'}
    if ($Slow) { $uart.Write('S') }
    else {
        $uart.Write('F')
        Start-Sleep -Milliseconds 35
        $uart.BaudRate=500000
    }
    Assert-Reply 'Y'
    Save-BoardLine "$protocol baud=$($uart.BaudRate) device=GW2AR-18C"
    if ($plan.params) { Invoke-MemoryPacket 'W' $plan.params }
    if ($plan.params2) { Invoke-MemoryPacket 'W' $plan.params2 }
    foreach ($pic in $plan.cases) {
        if ($Suite) {
            if ($pic.params) { Invoke-MemoryPacket 'W' $pic.params }
            if ($pic.params2) { Invoke-MemoryPacket 'W' $pic.params2 }
            if (!$v2 -and $pic.rhs) { Invoke-MemoryPacket 'W' $pic.rhs }
            for ($trial=1; $trial -le $Repeat; $trial++) {
                if ($v2) {
                    # A previous run may have used the second constant bank for scratch.
                    foreach ($key in 'params','params2') {
                        if ($pic.$key -and $trial -eq 1) { continue }
                        $part=if ($pic.$key) {$pic.$key} elseif ($pic.resident.$key) {$pic.resident.$key} else {$plan.$key}
                        if ($part) { Invoke-MemoryPacket 'C' $part -Restore }
                    }
                    if ($pic.rhs) { Invoke-MemoryPacket 'W' $pic.rhs }
                }
                if (!$v2 -or $pic.image) {Invoke-MemoryPacket 'W' $pic.image}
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
