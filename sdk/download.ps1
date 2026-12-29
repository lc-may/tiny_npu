param([string]$Port='COM27', [switch]$LoadFpga, [switch]$Test, [int]$Seconds=3,
      [switch]$Sdram, [switch]$MemoryTest, [switch]$Npu, [switch]$NpuTest, [switch]$Npu32,
      [switch]$RouteReg, [switch]$PostOverlap, [switch]$SameUpper)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
if ($NpuTest) {
    if (!$LoadFpga -or $MemoryTest) {throw 'NpuTest requires -LoadFpga and cannot run with MemoryTest.'}
    $Npu=$true
    $Test=$true
    $Seconds=[Math]::Max($Seconds,180)
}
if ($SameUpper) { $PostOverlap=$true }
if ($PostOverlap) { $RouteReg=$true }
if ($RouteReg) { $Npu32=$true }
if ($Npu32) { $Npu=$true }
if ($Npu) { $Sdram=$true }
if ($MemoryTest -and (!$Sdram -or !$LoadFpga -or $Test)) {
    throw 'MemoryTest overwrites SDRAM. Use -Sdram -LoadFpga -MemoryTest without -Test.'
}
$app=if ($NpuTest) {'nputest'} elseif ($MemoryTest) {'memtest'} else {'sram'}
if ($MemoryTest) { $Seconds=[Math]::Max($Seconds,60) }
& "$PSScriptRoot\build.cmd" "out/$app.frame"
if ($LASTEXITCODE) { throw 'SDK build failed' }
$frame=[IO.File]::ReadAllBytes("$PSScriptRoot\out\$app.frame")
$uart=[IO.Ports.SerialPort]::new($Port,115200,'None',8,'One')
$uart.ReadTimeout=3000
$uart.WriteTimeout=4000
try {
    Write-Host "Opening $Port for $app at 115200"
    $uart.Open()
    Write-Host "$Port opened"
    $uart.DiscardInBuffer()
    if ($LoadFpga) {
        & "$PSScriptRoot\fpga-build.ps1" -CheckOnly -Sdram:$Sdram -Npu:$Npu -Npu32:$Npu32 -RouteReg:$RouteReg -PostOverlap:$PostOverlap -SameUpper:$SameUpper
        $pr=Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\Programmer\bin\programmer_cli.exe'
        $variant=if ($Npu32) {'npu32'} elseif ($Npu) {'npu'} elseif ($Sdram) {'sdram'} else {'xip'}
        if ($RouteReg) { $variant='route_reg' }
        if ($PostOverlap) { $variant='post_overlap' }
        if ($SameUpper) { $variant='same_upper' }
        $fs="$root\fpga\$variant\impl\pnr\tangnano20k_$variant.fs"
        if (!(Test-Path $fs)) { throw 'Run fpga-build.ps1 first' }
        $scan=& $pr --scan
        if ($LASTEXITCODE -or ($scan -join ' ') -notmatch '0x0000081B' -or ($scan -join ' ') -notmatch '\b1 device\(s\) found') { throw 'Check JTAG chain' }
        & $pr -d GW2AR-18C -r 17 --freq 2.5MHz --fsFile $fs | Where-Object { $_ -match '\S' -and $_ -notmatch '%' }
        if ($LASTEXITCODE) { throw 'FPGA SRAM programming failed' }
        Start-Sleep -Milliseconds 400
        $banner=$uart.ReadExisting()
        if ($banner.Contains('BOOT')) { Write-Host 'BOOT' }
        elseif ($Sdram -and !($banner -replace 'tick','').Trim()) {
            # A short BOOT banner can be lost during JTAG configuration.
            # Only send the header. Require the loader's A before the payload.
            Write-Warning 'No UART banner captured, checking loader acknowledgement'
        } else { throw 'No BOOT prompt. Hold S2 across S1 reset, then retry without -LoadFpga.' }
    }
    $uart.Write($frame,0,16)
    $ack=$uart.ReadByte()
    if ($ack -ne 65) { throw "No A acknowledgement ($ack). Reset into BOOT first." }
    $uart.Write($frame,16,$frame.Length-16)
    $uart.ReadTimeout=6000
    $ack=$uart.ReadByte()
    if ($ack -ne 75) { throw "No K acknowledgement ($ack). Check UART/CRC." }
    Write-Host "$Port SRAM: $($frame.Length-20) bytes, CRC accepted"
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $log=''
    $sent=$false
    while ($timer.Elapsed.TotalSeconds -lt $Seconds) {
        $chunk=$uart.ReadExisting()
        if ($chunk) { Write-Host -NoNewline $chunk; $log+=$chunk }
        if ($MemoryTest -and $log -match 'SDRAM PASS|PANIC') { break }
        if ($NpuTest -and ($log.Contains('PANIC') -or ($sent -and ([regex]::Matches($log,'tick\r?\n')).Count -ge 2))) {break}
        if ($Test -and !$sent -and $log.Contains('sram')) {
            $uart.Write('Z')
            $sent=$true
        }
        Start-Sleep -Milliseconds 30
    }
    if ($NpuTest) {
        $uartLog=if ($Npu32) {'npu32test-uart.txt'} else {'nputest-uart.txt'}
        if ($RouteReg) { $uartLog="$variant-mb224-uart.txt" }
        if ($RouteReg) { $log="fs_sha256=$((Get-FileHash -LiteralPath $fs -Algorithm SHA256).Hash)`r`n"+$log }
        [IO.File]::WriteAllText("$PSScriptRoot/out/$uartLog",$log)
    }
    if ($NpuTest -and (!$log.Contains('NPU PASS') -or !$log.Contains('QPARAM PASS 4x8') -or
        !$log.Contains('PW PASS bytes=110592') -or
        ([regex]::Matches($log,'NODES PASS count=54')).Count -ne 2 -or
        !$log.Contains('NODES PASS count=99') -or
        ([regex]::Matches($log,'LOGITS PASS count=1000')).Count -ne 3)) {
        throw 'NPU test failed or timed out'
    }
    if ($NpuTest) {
        $times=[regex]::Matches($log,'FULL54 cycles=(\d+)[^\r\n]* npu_hz=(\d+) cpu_ticks=(\d+)')
        if ($times.Count -ne 3) {throw 'Missing full-network cycle counters'}
        foreach ($t in $times) {
            $ms=1000.0*[double]$t.Groups[1].Value/[double]$t.Groups[2].Value
            $wall=[double]$t.Groups[3].Value/27000
            Write-Host ('224x224 NPU {0:F3} ms, submit through wait {1:F3} ms' -f $ms,$wall)
            if ($wall -ge 1000 -or $ms -ge 1000 -or [Math]::Abs($ms-$wall) -gt 1.0) {
                throw 'Full-network timing target failed'
            }
        }
    }
    if ($MemoryTest) {
        if (!$log.Contains('SDRAM PASS') -or ([regex]::Matches($log,'PATTERN OK')).Count -ne 2) {
            throw 'SDRAM check failed or timed out'
        }
        foreach ($op in 'WR','RD') {
            if ($log -match "($op)_256KiB_CYC_HEX=([0-9a-fA-F]{8})") {
                $cycles=[Convert]::ToUInt32($Matches[2],16)
                Write-Host ("CPU $op loop {0:N3} MB/s" -f (262144.0 * 27 / $cycles))
            }
        }
    }
    if ($Test -and (!$log.Contains('FreeRTOS') -or !$log.Contains('Z') -or ([regex]::Matches($log,'tick\r?\n')).Count -lt 2)) {
        throw 'Missing FreeRTOS banner, UART echo or two heartbeat reports'
    }
} finally {
    $uart.Dispose()
}
