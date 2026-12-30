# Tang Nano 20K RISC-V SoC with Ibex and TinyNPU

[![Regression](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml/badge.svg)](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml)

A SystemVerilog system-on-chip for the **Sipeed Tang Nano 20K**. It combines a lowRISC Ibex RV32IMC CPU, a 32-bit AHB-Lite interconnect, APB4 peripherals, and an optional INT8 neural network accelerator. The repository includes the RTL, boot firmware, FreeRTOS SDK, model compiler, simulation testbenches, and FPGA build scripts.

[U55-32 comparison](#tinynpu-p4-vs-arm-ethos-u55-32) · [Quick start](#quick-start) · [Architecture](#architecture) · [Memory map](#memory-map) · [Firmware](#firmware-and-boot) · [TinyNPU](#tinynpu) · [FPGA](#fpga-implementation) · [Verification](#verification) · [Repository layout](#repository-layout) · [Documentation](#documentation)

## TinyNPU P4 vs. Arm Ethos-U55-32

Both designs peak at **32 INT8 multiply-accumulates (MACs) per cycle**. Across four vision models, TinyNPU P4 used **1.19× to 1.38×** the cycles estimated for the Ethos-U55-32 High End configuration.

TinyNPU P4 was **measured on the FPGA at 54 MHz**. Arm Vela 5.3.0 **estimated U55-32 performance at 500 MHz**. The cycle ratio is P4 cycles divided by estimated U55-32 cycles. The two systems have different clocks and memory bandwidths, so their latency ratio is larger.

| Vision model | P4 cycles | U55-32 est. cycles | Cycle ratio | P4 time | U55-32 est. time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual Wake Words | 945,730 | 683,885 | 1.38× | 17.514 ms | 1.368 ms |
| **ResNet8** | **910,410** | **705,230** | **1.29×** | **16.859 ms** | **1.410 ms** |
| MobileNetV2 | 30,914,139.5 | 22,962,140 | 1.35× | 572.484 ms | 45.924 ms |
| EfficientNet-Lite0 | 33,984,691.5 | 28,644,550 | 1.19× | 629.346 ms | 57.289 ms |

Both toolchains start from the same quantized TFLite models. Each P4 result averages two batch-1 runs of the same input on the Tang Nano 20K. Timing covers NPU execution through Softmax and excludes preprocessing and UART transfers.

- **Dense 3×3 convolution.** P4 caches input rows and overlaps weight loads with computation. On ResNet8, this cut SDRAM reads by **51.4%** and inference time by **18.7%** compared with P3. P3 remains faster for standalone clipping, lookup tables and concatenation.
- **Model coverage.** P4 runs all four vision graphs entirely on the NPU. For [keyword spotting](evaluation/npu/reports/npu_p4_dense_uart.txt), Ibex prepares the first convolution's input, and the full CPU/NPU pipeline averages **15.341 ms** across ten runs from quantized audio features. Vela maps all five graphs to the U55-32 without CPU fallback.

[FPGA measurements](evaluation/npu/reports/npu_p4_dense_public_board.csv) · [20 operator comparisons](evaluation/npu/reports/npu_p4_dense_compare.csv) · [TinyNPU vs. Ethos-U55 ISA comparison](docs/npu_isa_zh.md#7-arm-ethos-u55-指令对照) · [P4 design and benchmarks](docs/npu_p4_dense_zh.md) · [U55-32 estimates](evaluation/npu/reports/npu_u55_32_efficiency.csv) · [P3 comparison and methodology](docs/npu_vs_u55_32_zh.md)

## Quick start

You can start with a bare-metal ROM self-test, load a FreeRTOS application over UART, or run inference on TinyNPU. For accelerator development, the same 64-byte command descriptors drive the C11 reference model, the RTL simulator, and the FPGA. This lets you check a new operator on a host before synthesizing hardware.

**Manuals** · [SoC architecture (PDF)](docs/architecture_zh.pdf) · [TinyNPU index](docs/npu_index_zh.md) · [C11 reference model](docs/npu_c_model_zh.md) · [All documents](docs/)

Run the examples from the repository root. Bash commands target Linux or WSL. Board automation uses Windows PowerShell. The repository includes the [Ibex sources](third_party/ibex/VENDORED.md) and [FreeRTOS kernel](third_party/FreeRTOS-Kernel/).

```bash
git clone https://github.com/lc-may/tiny_npu.git
cd tiny_npu
```

### Run TinyNPU on your computer

Start here to explore the accelerator without an FPGA. You need a C11 compiler available as `cc` and Python 3 with its standard library. The repository includes the weights and commands for the [ped035 detector](evaluation/npu/yolo/ped035/).

```bash
TN_P2=p2 bash dv/run_tn_model.sh
```

The P2 suite exercises all 21 opcodes and a 128-command detection graph. A successful run ends with `PASS C model: 67 lists, 21 opcodes, 199 tensors, 3400728 bytes`. See the [C model guide](docs/npu_c_model_zh.md) for a standalone C example.

### Simulate the SoC

For the full base SoC regression, install Icarus Verilog (`iverilog` and `vvp`), Verilator 5, GCC/G++, GNU Make, Python 3, and the `riscv64-unknown-elf-` GCC and binutils toolchain with RV32IMC support.

```bash
bash dv/run_regression.sh
```

The script checks the memory map, memories, peripherals, bus protocols, and firmware running on Ibex. Look for `21 passed, 0 failed, 0 skipped`. Missing tools can produce `SKIP` locally. The [CI workflow](.github/workflows/regression.yml) rejects skipped tests. XIP, SDRAM, and TinyNPU have [separate test suites](#verification).

## Architecture

```mermaid
flowchart TD
    CPU["Ibex RV32IMC"] -->|Instruction and data ports| OBI["OBI to AHB-Lite adapter"]
    OBI --> AHB["32-bit AHB-Lite interconnect"]
    AHB --> ROM["32 KiB ROM"]
    AHB --> SRAM["32 KiB CPU SRAM"]
    AHB -.-> XIP["4 MiB Flash XIP window"]
    AHB --> APB["AHB-Lite to APB4 bridge"]
    APB --> IO["UART · SPI master · GPIO · Timer"]
    APB -.->|Control and status| NPU["TinyNPU P4<br/>Local SRAM<br/>54.66 KiB"]
    AHB -.->|CPU access| MEM["Shared SDRAM<br/>8 MiB"]
    NPU -.->|DMA| MEM
```

Dashed connections depend on the selected FPGA build. The [board wrapper](rtl/fpga/fpga_top.sv) handles clocks, reset, and pins. The [SoC top level](rtl/soc_top.sv) connects the following blocks.

- **CPU and buses.** The [Ibex wrapper](rtl/core/ibex_ahb_cpu.sv) merges instruction and data requests onto a single AHB-Lite master through the [OBI adapter](rtl/interconnect/obi_to_ahb_adapter.sv). The [APB bridge](rtl/interconnect/ahb_to_apb_bridge.sv) handles byte strobes, wait states, and peripheral errors.
- **Peripherals.** The [APB devices](rtl/peripherals/) provide a serial console, a configurable SPI master, GPIO for LEDs and buttons, and a 64-bit machine timer. The timer and UART drive level interrupts on `irq_timer_i` and `irq_fast_i[0]`.
- **Memory.** The CPU boots from on-chip ROM. SRAM holds writable data and can also run downloaded code. Optional execute-in-place (XIP) hardware fetches code from the U2 SPI Flash. The header SPI master is independent of the Flash interface.
- **Acceleration.** In NPU builds, the CPU runs at 27 MHz and TinyNPU and its SDRAM controller run at 54 MHz. A [clock-domain bridge](rtl/npu/tn_bridge.sv) carries CPU requests across the two domains. TinyNPU reads commands, weights, and activations directly from shared SDRAM.
- **TinyNPU local SRAM.** The P4 core has **54.66 KiB** of private SRAM for [activations (32 KiB) and weights (16 KiB)](rtl/npu/tn_operand_cache.sv), [lookup tables (4 KiB)](rtl/npu/tn_route.sv), [3×3 convolution rows (2 KiB)](rtl/npu/tn_dense_rows.sv) and the [Softmax table (672 B)](rtl/npu/tn_softmax.sv). These buffers sit outside the CPU address map. The total excludes DMA buffers, queues and global average pooling accumulators.

## Memory map

| CPU address range, inclusive | Size | Interface | Function |
| --- | ---: | --- | --- |
| `0x0000_0000–0x0000_7FFF` | 32 KiB | AHB-Lite | Boot ROM, reset entry at `0x0000_0080` |
| `0x1000_0000–0x103F_FFFF` | 4 MiB | AHB-Lite | Read-only Flash window in XIP builds |
| `0x2000_0000–0x2000_7FFF` | 32 KiB | AHB-Lite | On-chip SRAM |
| `0x3000_0000–0x307F_FFFF` | 8 MiB | AHB-Lite | Shared memory in SDRAM and NPU builds |
| `0x4000_0000–0x4000_0FFF` | 4 KiB | APB4 | UART |
| `0x4000_1000–0x4000_1FFF` | 4 KiB | APB4 | SPI master |
| `0x4000_2000–0x4000_2FFF` | 4 KiB | APB4 | GPIO |
| `0x4000_3000–0x4000_3FFF` | 4 KiB | APB4 | Timer, `mtime` and `mtimecmp` |
| `0x4000_4000–0x4000_4FFF` | 4 KiB | APB4 | Reserved for SYSCTRL |
| `0x4000_5000–0x4000_5FFF` | 4 KiB | APB4 | TinyNPU command and status registers in NPU builds |

See the [register map](docs/memory_map.md), [RTL address definitions](rtl/soc_pkg.sv), [firmware addresses](sdk/include/soc_map.h), and [TinyNPU memory layout](docs/npu_config_zh.md). Writes to ROM and accesses to unmapped regions produce a two-cycle AHB-Lite error response.

## Firmware and boot

The [SDK Makefile](sdk/Makefile) builds two ROM images from [the same boot source](sdk/boot/main.c). Choose the image that matches the FPGA build.

```bash
make -C sdk all firmware
```

| Output under `sdk/out/` | Purpose |
| --- | --- |
| `firmware.hex` | Default `fpga/build.tcl` image. Runs the Ibex self-test, UART echo, and timer-driven LED heartbeat. |
| `boot.hex` | Boot ROM for XIP, SDRAM, and NPU builds. Checks the Flash image and falls back to the UART loader. |
| `sram.bin` and `sram.frame` | Raw FreeRTOS application and its framed UART download image. |
| `xip.img` | FreeRTOS Flash application with a 256-byte header. The entry point is `0x1000_0100`. |

To change the compiler prefix, use `make -C sdk all firmware CROSS=riscv32-unknown-elf-`. The [FreeRTOS V11.3.3 application](sdk/app/main.c) uses two statically allocated tasks for LED updates, serial echo, and a periodic `tick` message.

### Load an application over UART

Hold **S2**, press and release **S1**, then release **S2**. Both ROMs enter the loader and print `BOOT` at **115200 baud, 8N1**. Close the serial terminal before sending the image. With `pyserial` installed, run the following on the host that owns the serial port.

```bash
python3 sdk/tools/boot_send.py /dev/ttyUSB1 sdk/out/sram.bin
```

Replace `/dev/ttyUSB1` with your port. The loader checks the address range, entry point, and CRC-32. The lower 28 KiB of SRAM are available to the application. The upper 4 KiB hold ROM firmware data and stack. Application changes only require a rebuild and another UART transfer while the FPGA configuration stays loaded.

For XIP, the CPU window starts at U2 Flash offset `0x400000`. The board shares this chip with FPGA configuration data. Check the existing contents and follow the [SDK Flash layout and deployment notes](sdk/README.md) before writing an image. The SRAM examples below leave Flash unchanged.

## TinyNPU

TinyNPU is a descriptor-driven INT8 accelerator. Ibex writes a command list into SDRAM, submits the base address and count over APB, and polls for completion. The accelerator fetches each descriptor, validates its fields, performs DMA and computation, and records the last command index, cycle counts, and DMA word counts.

The [P0 build](docs/npu_p0_zh.md) uses 32 multiply-accumulate lanes. Tensors use NHWC layout with channels padded to groups of four. Weights are packed by groups of four output channels. Per-channel bias, multiplier, and shift records control integer requantization.

| Operator family | Supported operations in the full build |
| --- | --- |
| Convolution and projection | `CONV3`, `PW`, `DW`, `DW5`, `DENSE3`, `FC` |
| Arithmetic and activation | `ADD`, `MUL`, `RELU6`, `SILU`, `LUT`, `EW` (P5 and P6) |
| Pooling and reduction | `GAP`, `MAX5`, `MAXPOOL`, `AVGPOOL`, `SOFTMAX` |
| Tensor layout | `UP2`, `CONCAT`, `SLICE`, `IM2COL3` |
| Bilinear resize | `BILINEAR2` for asymmetric 2× interpolation on `-P2 p2` through `-P2 p6` |

[P5](docs/npu_p5_ew_zh.md) adds broadcast arithmetic and channel views. [P6](docs/npu_p6_windows_zh.md) supports rectangular kernels, independent strides and dilation, and optional residual addition, clipping and SiLU in that order. All [48 convolution cases](evaluation/npu/reports/npu_p6_windows.csv) compiled to one P6 descriptor each and passed on the FPGA. The [TinyNPU v1 instruction set](docs/npu_isa_zh.md) maps all 22 opcodes to their C implementations and test vectors. See the [configuration and ABI guide](docs/npu_config_zh.md) for bitstream options and registers.

[P7 software optimizations](docs/npu_p7_software_zh.md) use the same P6 bitstream. Compile with `--target p2_p7` and load with `-P2 p6`. The compiler selects broadcast modes, fuses or splits residuals based on prefetch cost, removes eligible tensor copies and packs single-channel inputs. See [FPGA results and U55-32 estimates](evaluation/npu/reports/npu_p7_summary.csv) and the [historical comparison](evaluation/npu/reports/npu_p7_history.csv).

### Develop and verify an operator

1. Define the operation in the [shared ABI header](sdk/include/tiny_npu_ops.h). Implement validation, buffer sizes, and arithmetic in the [C11 model](tools/tinynpu/tn_model.c). Use `tn_model_step` for a single operation or `tn_model_run` to capture a sequence of intermediate tensors.
2. Add known answers to the [C tests](dv/tb_tn_model.c) and packed inputs to the [vector generator](dv/tn_model_vectors.py). Run `TN_P2=p0 bash dv/run_tn_model.sh`.
3. Implement the corresponding [accelerator RTL](rtl/npu/). Run the command below to compare each tensor, status, index, and DMA word count against the C model.
4. Run the [FPGA test](#run-the-tinynpu-board-suite) with the same inputs and read back the outputs. Use RTL or board counters for performance measurements. The C model is functional and does not predict clock cycles.

```bash
TN_P2=p0 bash dv/run_tn_model.sh --rtl
```

The RTL test needs Icarus Verilog, Verilator 5, a host C/C++ toolchain, Make, and Python 3. It uses the streaming SDRAM controller by default. Set `TN_STREAM=0` to exercise the DMA interface with variable response latency.

SDRAM builds and simulations use [prepare_sdram.py](fpga/prepare_sdram.py) to stage the Sipeed NESTang controller and PLL sources. The script looks in `../examples` or the directory named by `SIPEED_EXAMPLES`. If the files are absent, it downloads a pinned revision and checks the source hashes.

### Compile and run a network

The [model compiler](tools/tinynpu/) accepts supported static, batch-one ONNX graphs. It calibrates activations, quantizes weights, allocates SDRAM, and emits packed commands and tensors for the TinyNPU v1 ABI used by P0. PyTorch users can export a model to ONNX. The optional `--hybrid` mode partitions supported CPU operations and NPU command sequences into a shared-memory execution plan.

To try the compiler with a small residual classifier, use a Python 3.12 environment and a fresh output directory.

```bash
python3.12 -m venv ~/venvs/tinynpu
source ~/venvs/tinynpu/bin/activate
python -m pip install -r tools/tinynpu/requirements.txt
python -m tools.tinynpu.selftest --out work/classifier --rtl
```

The [compiler guide](docs/npu_toolchain_zh.md) covers `inspect`, `export-torch`, `compile`, and `verify`. The [public model application](sdk/app/u55_models/README.md) provides a separate path for Visual Wake Words, ResNet8, MobileNetV2, EfficientNet-Lite0, and keyword spotting. It uses Vela to check Ethos-U55 compatibility and converts the original quantized TFLite models to TinyNPU's own command format.

## FPGA implementation

The target device is the **Gowin GW2AR-LV18QN88C8/I7**. Select a hardware configuration before building firmware or choosing a board test.

| Build entry | Hardware and intended use |
| --- | --- |
| [`fpga/build.tcl`](fpga/build.tcl) | Base SoC with the bare-metal ROM self-test |
| `sdk/fpga-build.ps1` | SDK boot ROM with UART loading and Flash XIP |
| `sdk/fpga-build.ps1 -Sdram` | XIP plus 8 MiB of SDRAM |
| `sdk/fpga-build.ps1 -Npu` or `-Npu32` | XIP, SDRAM, and the first seven NPU opcodes with 16 or 32 MAC lanes |
| `sdk/fpga-build.ps1 -P2 full_pipe` | Full 20-opcode accelerator and pipelined SDRAM interface |
| `sdk/fpga-build.ps1 -P2 p0` | Same 20 opcodes with wider activation reuse, grouped DMA reads and queued same-page writes |
| `sdk/fpga-build.ps1 -P2 p1` | [P1 memory optimizations](docs/npu_p1_memory_zh.md) with native BL4, coalesced reads, double buffering and DMA queues. Retains Flash XIP |
| `sdk/fpga-build.ps1 -P2 p2` | [P2 window operations](docs/npu_p2_window_zh.md) with cached VALID pooling and native 2× bilinear resize. Retains Flash XIP |
| `sdk/fpga-build.ps1 -P2 p3` | [P3 streaming operations](docs/npu_p3_stream_zh.md) with burst reads for LUT, clipping and concatenation, interleaved GAP sums and nearest-neighbor row reuse |
| `sdk/fpga-build.ps1 -P2 p4` | [P4 dense 3×3 convolution](docs/npu_p4_dense_zh.md) with input row reuse, contiguous tap reads and overlapping weight loads |

See the [configuration matrix](docs/npu_config_zh.md) for the intermediate YOLO, P1, and P2 builds.

The SDK PowerShell scripts expect a WSL distribution named `Ubuntu2204` and the Gowin installation in `../Gowin_V1.9.11.03_Education_x64`. If your setup differs, check the paths in [build.cmd](sdk/build.cmd), [fpga-build.ps1](sdk/fpga-build.ps1), [download.ps1](sdk/download.ps1), and [yolo-board.ps1](sdk/yolo-board.ps1).

### Build the base ROM self-test

With the RISC-V toolchain and Gowin `gw_sh` on your path, run the following in Bash.

```bash
make -C sdk firmware
(cd fpga/build && gw_sh ../build.tcl)
```

Check the synthesis log for `EX3988`, which indicates a missing ROM initialization file. Use Gowin Programmer to load `fpga/build/impl/pnr/tangnano20k_soc.fs` into the FPGA's configuration SRAM. Open the serial console at 115200 baud and press S1 with S2 released. Expect `IBEX PASS`, a blinking LED0, and UART echo. `IBEX FAIL xx` identifies a failing test in [the firmware](sdk/boot/main.c).

### Run FreeRTOS from SRAM

Connect the target board, close other serial and JTAG clients, and replace `COM27` with your board's serial port. The PowerShell commands configure the FPGA over JTAG, then transfer the application over UART. If a valid XIP image already occupies Flash, hold S2 during configuration to force the UART loader.

```powershell
.\sdk\fpga-build.ps1
.\sdk\download.ps1 -LoadFpga -Port COM27 -Test
```

The test checks the FreeRTOS banner, serial echo, and heartbeat. After editing [the application](sdk/app/main.c), enter the loader with S2 and S1 and run `.\sdk\download.ps1 -Port COM27 -Test` again. Rebuild the bitstream whenever you change RTL, constraints, or ROM contents.

### Run the TinyNPU board suite

First run `TN_P2=p0 bash dv/run_tn_model.sh --rtl` in WSL to create the test plan and reference tensors. Then run the following in PowerShell. This temporarily replaces the running FPGA configuration and overwrites the SDRAM test buffers.

```powershell
.\sdk\fpga-build.ps1 -P2 p0
.\sdk\fpga-build.ps1 -P2 p0 -CheckOnly
.\sdk\yolo-board.ps1 -P2 p0 -Suite tn_model_p0 -Port COM27
wsl.exe -d Ubuntu2204 -- env TN_P2=p0 python3 -B -m dv.tn_model_vectors --board
```

The final command compares saved board data with the reference and writes `work/p1/tn_model_p0/results.csv`. The [board test guide](docs/npu_usage_zh.md) also covers the smaller NPU variants and application-specific test plans.

## Verification

| Command | What it checks |
| --- | --- |
| [`bash dv/run_regression.sh`](dv/run_regression.sh) | Base SoC regression, including randomized bus traffic, protocol assertions, Ibex firmware, and ROM image consistency |
| [`bash dv/run_ibex_sim.sh`](dv/run_ibex_sim.sh) | Seven Ibex runs covering interrupts, traps, SPI, bad boot frames, and UART loading of FreeRTOS |
| [`bash dv/run_sva_mutants.sh`](dv/run_sva_mutants.sh) | Whether the bus assertions catch deliberately injected RTL faults |
| [`bash dv/run_xip.sh`](dv/run_xip.sh) | Flash image rejection, XIP instruction fetch, and FreeRTOS startup |
| [`bash dv/run_sdram.sh`](dv/run_sdram.sh) | Memory arbitration, masks, refresh, and strided DMA |
| [`bash dv/run_tn_mac.sh`](dv/run_tn_mac.sh) | 16- and 32-lane MAC arrays, including Gowin primitives when `GOWIN_PRIM` points to `prim_sim.v` |
| [`bash dv/run_hybrid_runtime.sh`](dv/run_hybrid_runtime.sh) | Host-side CPU kernels, plan validation, timeouts, and NPU error propagation |
| [`TN_P2=p0 bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | The P0 operator suite and detector graph against the C11 model |
| [`TN_P2=p1 bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | 47 lists including vector tails, channel wrap, PW prefetch and DMA traffic checks |
| [`TN_P2=p2 bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | 67 lists covering all 21 opcodes, including odd dimensions, row limits and native bilinear equivalence |
| [`TN_P2=p3 bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | 83 lists covering block boundaries, independent concatenation streams, GAP limits and nearest-neighbor fallback |
| [`TN_P2=p4 bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | 103 lists covering line length limits, padding, stride, tile boundaries and wide weight refills |

### Recorded FPGA and simulation results

The [P4 build](docs/npu_p4_dense_zh.md) uses the 2 KiB routing buffer for dense 3×3 input rows. On the Tang Nano 20K at 54 MHz, [ResNet8](evaluation/npu/reports/npu_p4_dense_public_board.csv) takes **16.859 ms**, down from 20.727 ms on P3. P4 keeps all 21 opcodes, interleaved global pooling, nearest-neighbor row reuse and Flash XIP. Standalone clipping, LUT and concatenation return to the scalar path. The [operator measurements](evaluation/npu/reports/npu_p4_dense_compare.csv) quantify the trade-off.

The [P3 build](docs/npu_p3_stream_zh.md) accelerates five standalone operators selected from the largest cycle gaps in the P2 comparison. On the same 16×16×16 inputs, [FPGA measurements](evaluation/npu/reports/npu_p3_stream_compare.csv) show 2.12× to 4.93× speedups over P2 at 54 MHz. The routed SoC retains Flash XIP and uses all 46 block RAMs.

The [P2 window build](docs/npu_p2_window_zh.md) adds native 2× bilinear resize and processes stride-2 VALID pooling in the existing activation banks. [All 67 FPGA cases](evaluation/npu/reports/npu_p2_window_board.csv) passed at 54 MHz. With the same 16×16×16 input, [two board runs per case](evaluation/npu/reports/npu_p2_window_probes.csv) measured 16.51× speedup for bilinear resize, 7.91× for 2×2 average pooling and 7.86× for 3×3 max pooling relative to P1. Use `--target p2_p2` to enable the ONNX compiler's asymmetric linear resize mapping.

The [P0 implementation](docs/npu_p0_zh.md) uses 17,225 of 20,736 logic units, 6,773 of 15,915 registers, 44 of 46 block RAMs, and 20 of 24 DSP blocks for the complete SoC. The NPU runs at 54 MHz. Its estimated maximum frequency after routing is 56.988 MHz.

The [P1 memory build](docs/npu_p1_memory_zh.md) retains Flash XIP. The routed SoC uses 17,852 logic units, 6,801 registers, 45 of 46 block RAMs and 20 of 24 DSP blocks. It meets 54 MHz with 0.044 ns of setup slack. All [47 FPGA cases](evaluation/npu/reports/npu_p1_memory_board.csv) matched the reference across 128,052 bytes of readback and all DMA word counts. In [two board runs per vision model](evaluation/npu/reports/npu_p1_memory_public_board.csv), P1 reduced NPU time by 7.94% to 21.00% relative to P0 on the same input.

The [P0 regression](evaluation/npu/reports/npu_p0_board.csv) covers 42 command lists and all 20 opcodes. The simulator checked **172 tensors totaling 3,281,220 bytes**. The board returned **126,796 bytes** that matched the C model. DMA read and write counts agreed for all 42 lists. The [UART log](evaluation/npu/reports/npu_p0_uart.txt) records the bitstream and firmware hashes.

The simulator captures each layer before the next command can overwrite it. For `ped035`, the board reads the three final detection heads after all 128 commands finish. This test uses a deterministic synthetic input. See the [P3 and Ethos-U55-32 comparison](docs/npu_vs_u55_32_zh.md) for FPGA measurements of four vision networks, hybrid keyword spotting and 20 operator tests alongside Vela estimates.

### Design limits

- UART and SPI have single-byte transmit registers. A write while busy returns a bus error. Only SPI chip select 0 reaches a board pin.
- The Ibex debug module is disconnected. TinyNPU completion uses polling. A software timeout does not cancel an active DMA transfer.
- The clock checks do not establish external I/O timing margins. Gowin can report `PR1014` for generic clock routing on `clk_27m_d`.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`rtl/`](rtl/) | SystemVerilog CPU wrapper, interconnect, memories, peripherals, TinyNPU, and board logic |
| [`dv/`](dv/) | SystemVerilog, C, and C++ testbenches, assertions, vector generators, and regression scripts |
| [`fpga/`](fpga/) | Gowin Tcl entry points, pin and timing constraints, and SDRAM source preparation |
| [`sdk/`](sdk/) | Boot firmware, FreeRTOS applications, board support, drivers, and UART/JTAG tools |
| [`tools/tinynpu/`](tools/tinynpu/) | C11 reference model, ONNX compiler, quantization, and package verification |
| [`evaluation/npu/`](evaluation/npu/) | Model fixtures, operator studies, FPGA measurements, and archived reports |
| [`third_party/`](third_party/) | Vendored Ibex and FreeRTOS sources with their licenses |
| [`docs/`](docs/) | Hardware and software manuals, diagrams, and verification guides |

A fresh checkout can start without `work/`. Scripts create it for generated vectors, simulation logs, downloaded datasets, and board captures. Git ignores it along with `sdk/out/` and generated FPGA build products. Back up original models, training checkpoints, and board captures before cleaning local files. Published results live in [`evaluation/npu/reports/`](evaluation/npu/reports/README.md).

## Documentation

Browse the [documentation directory](docs/) and [architecture diagrams](docs/figures/). The language column identifies the original language of each guide.

### SoC and firmware

| Guide | Language | Topics |
| --- | --- | --- |
| [Architecture manual](docs/architecture_zh.md) · [PDF](docs/architecture_zh.pdf) · [Offline HTML](docs/architecture_zh.html) | Chinese | Board connections, RTL, boot sequence, FreeRTOS, Flash XIP, and build flow |
| [Memory map and registers](docs/memory_map.md) | Indonesian | Address decoding, register fields, interrupts, and bus errors |
| [UART boot protocol](docs/boot_protocol.md) | Indonesian | Frame layout, CRC, loader responses, and SRAM limits |
| [AHB-Lite to APB4 simulation](docs/ahb_bridge_simulation.md) | Indonesian | Icarus testbench, bridge timing, failure cases, and waveforms |
| [SDK guide](sdk/README.md) | Chinese | Toolchain setup, firmware targets, serial downloads, and Flash layout |

### TinyNPU and model deployment

| Guide | Language | Topics |
| --- | --- | --- |
| [TinyNPU documentation index](docs/npu_index_zh.md) | Chinese | Reading order and source entry points |
| [Hardware design](docs/npu_design_zh.md) | Chinese | Clock domains, dispatch, DMA, MAC array, caches, and postprocessing |
| [Configuration and ABI](docs/npu_config_zh.md) | Chinese | Build variants, registers, descriptors, tensor layout, and quantization |
| [TinyNPU v1 instruction set](docs/npu_isa_zh.md) | Chinese | Opcode encodings, operands, integer arithmetic, and a worked C model example |
| [TinyNPU vs. Arm Ethos-U55 ISA comparison](docs/npu_isa_zh.md#7-arm-ethos-u55-指令对照) | Chinese | TinyNPU opcodes and their closest U55 operations, with [Vela command counts](evaluation/npu/reports/npu_isa_u55_32.csv) |
| [C11 reference model](docs/npu_c_model_zh.md) | Chinese | Single operators, command lists, traces, and hardware comparisons |
| [Usage guide](docs/npu_usage_zh.md) | Chinese | SDK calls, tiling, model preparation, simulation, and board tests |
| [Verification guide](docs/npu_verification_zh.md) | Chinese | Directed tests, full-pipeline regression, timing, and board evidence |
| [P0 optimizations](docs/npu_p0_zh.md) | Chinese | Feature switches, streaming RTL comparison, FPGA cost and measured latency |
| [P1 memory optimizations](docs/npu_p1_memory_zh.md) | Chinese | BL4 controller, DMA scheduling, routed FPGA resources, RTL and board results |
| [P2 window operations](docs/npu_p2_window_zh.md) | Chinese | Shared row buffers, operator limits, C and ONNX tests, and measured FPGA performance |
| [P3 streaming operations](docs/npu_p3_stream_zh.md) | Chinese | Hard Swish, GAP, ReLU6, concatenation and nearest-neighbor resize with P2 and U55-32 comparisons |
| [P4 dense 3×3 convolution](docs/npu_p4_dense_zh.md) | Chinese | ResNet8 layer timings, line buffer limits, FPGA results and reproduction steps |
| [P5 elementwise operations](docs/npu_p5_ew_zh.md) | Chinese | Broadcast masks, channel views, and FPGA results |
| [P6 convolution windows and fusion](docs/npu_p6_windows_zh.md) | Chinese | U55-32 comparison, post-route resources, and [338 FPGA runs](evaluation/npu/reports/npu_p6_board.csv) |
| [P7 software optimizations](docs/npu_p7_software_zh.md) | Chinese | Compiler coverage, paired FPGA measurements, public U55 results and Vela estimates |
| [PyTorch and ONNX toolchain](docs/npu_toolchain_zh.md) | Chinese | Export, calibration, INT8 compilation, and validation |
| [Hybrid CPU/NPU runtime](docs/npu_hybrid_zh.md) | Chinese | Graph partitioning, CPU kernels, shared buffers, and TNHY plans |
| [Public model porting](docs/npu_u55_models_zh.md) · [SDK application](sdk/app/u55_models/README.md) | Chinese | Quantized TFLite models, Vela checks, conversion, and FPGA inference |
| [TinyNPU P3 vs. Arm Ethos-U55-32](docs/npu_vs_u55_32_zh.md) | Chinese | P3 board timings for five models and 20 operator tests, hardware and model coverage, and U55-32 Vela estimates |
| [Evaluation archive](evaluation/npu/reports/README.md) | Chinese | CSV results, raw UART records, and experiment reports |

## License

This project builds on the [Tang Nano 20K Ibex SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139) by Alphonsus Aditya Putera Wahyudi.

Copyright 2026 Alphonsus Aditya Putera Wahyudi.

The original project code is licensed under [Apache 2.0](LICENSE). The vendored [lowRISC Ibex](third_party/ibex/VENDORED.md) sources retain their [Apache 2.0 license](third_party/ibex/LICENSE). The FreeRTOS kernel retains its [MIT license](third_party/FreeRTOS-Kernel/LICENSE.md).
