# Only reconfigure FPGA SRAM and load the standalone SRAM application.
# This overwrites the beginning of TN_A and TN_B in SDRAM. No Flash writes.
param([string]$Port='COM27')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$dir = Join-Path $root 'work\p7\pack'
$frameFile = Join-Path $dir 'p7_pack.frame'
$fs = Join-Path $root 'fpga\p2_p6\impl\pnr\tangnano20k_p2_p6.fs'
$programmer = Join-Path (Split-Path $root) 'Gowin_V1.9.11.03_Education_x64\Programmer\bin\programmer_cli.exe'
& "$root\sdk\fpga-build.ps1" -CheckOnly -P2 p6
$frame = [IO.File]::ReadAllBytes($frameFile)
if ($frame.Length -lt 24 -or $frame.Length -gt (28*1024+20) -or
    [BitConverter]::ToUInt32($frame,0) -ne 0x544F4F42 -or
    [BitConverter]::ToUInt32($frame,4) -ne 0x20000000 -or
    [BitConverter]::ToUInt32($frame,8) -ne ($frame.Length - 20) -or
    [BitConverter]::ToUInt32($frame,12) -ne 0x20000000) { throw 'Invalid SRAM frame' }
$lines = @(
    'fs_sha256=' + (Get-FileHash -LiteralPath $fs -Algorithm SHA256).Hash.ToLowerInvariant()
    'frame_sha256=' + (Get-FileHash -LiteralPath $frameFile -Algorithm SHA256).Hash.ToLowerInvariant()
)
$uart = [IO.Ports.SerialPort]::new($Port,115200,'None',8,'One')
$uart.ReadTimeout = 10000
$uart.WriteTimeout = 10000
$uart.ReadBufferSize = 16384
try {
    $uart.Open()
    $uart.DiscardInBuffer()
    $scan = & $programmer --scan
    if ($LASTEXITCODE -or ($scan -join ' ') -notmatch '0x0000081B' -or
        ($scan -join ' ') -notmatch '\b1 device\(s\) found') { throw 'Check JTAG chain' }
    & $programmer -d GW2AR-18C -r 17 --freq 2.5MHz --fsFile $fs |
        Where-Object { $_ -match '\S' -and $_ -notmatch '%' }
    if ($LASTEXITCODE) { throw 'FPGA SRAM programming failed' }
    Start-Sleep -Milliseconds 400
    Write-Host "$Port BOOT=$($uart.ReadExisting().Contains('BOOT'))"
    $uart.Write($frame,0,16)
    if ($uart.ReadByte() -ne 65) { throw 'Loader did not acknowledge the SRAM header' }
    $uart.Write($frame,16,$frame.Length-16)
    if ($uart.ReadByte() -ne 75) { throw 'Loader did not accept the SRAM application CRC' }
    for ($i = 0; $i -lt 52; ++$i) {
        $line = $uart.ReadLine().Trim()
        Write-Host $line
        if ($i -eq 0) {
            if ($line -ne 'PACK1 hz=27000000 samples=5 trials=10') { throw 'Wrong pack firmware' }
        } elseif ($i -eq 51) {
            if ($line -ne 'PACK PASS') { throw 'Packing tests failed' }
        } elseif ($line -notmatch '^PACK sample=\d+ trial=\d+ first=[67] p6_ticks=[1-9]\d* p7_ticks=[1-9]\d* PASS$') {
            throw "Invalid packing result $line"
        }
        $lines += $line
    }
    [IO.File]::WriteAllLines((Join-Path $dir 'uart.log'), [string[]]$lines, [Text.Encoding]::ASCII)
} finally {
    $uart.Dispose()
}
