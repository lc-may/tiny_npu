# Tang Nano 20K RISC-V SoC with Ibex and TinyNPU

[![Regression](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml/badge.svg)](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml)

A SystemVerilog system-on-chip for the **Sipeed Tang Nano 20K**. It combines a lowRISC Ibex RV32IMC CPU, a 32-bit AHB-Lite interconnect, APB4 peripherals, and an optional INT8 neural network accelerator. The repository includes the RTL, boot firmware, FreeRTOS SDK, model compiler, simulation testbenches, and FPGA build scripts.

[U55-32 comparison](#tinynpu-vs-arm-ethos-u55-32) · [Quick start](#quick-start) · [Architecture](#architecture) · [Memory map](#memory-map) · [Firmware](#firmware-and-boot) · [TinyNPU](#tinynpu) · [FPGA](#fpga-implementation) · [Verification](#verification) · [Repository layout](#repository-layout) · [Documentation](#documentation)

## TinyNPU vs. Arm Ethos-U55-32

TinyNPU v2 can also import quantized ESP-DL files directly. See the [converter](tools/tinynpu/v2/espdl/README.md), [model coverage and verification](docs/npu/v2/espdl_zh.md), and [comparison with published ESP-DL results](evaluation/npu/v2/reports/espdl_compare.csv).

The TinyNPU v1 build uses **32 INT8 MACs, 22 opcodes and 64-byte descriptors**. The ONNX compiler targets the same TinyNPU v1 ISA as the C model and the FPGA. Build with `sdk/fpga-build.ps1 -Npu`. The results below cover v1. See the [v2 development status](docs/npu/v2/README.md) for the new ISA and validation plan.

**TinyNPU v2.0** pairs a stateful command stream with a pipelined [v2 compute engine](rtl/npu/v2/compute/). The [compact design](docs/npu/v2/compact_zh.md) uses at most 31,326 bytes of NPU storage including all registers. See the [quantization checks](docs/npu/v2/quant_exact_zh.md), [earlier FPGA cycle measurements](docs/npu/v2/overlap_zh.md) and [operator coverage](docs/npu/v2/coverage_zh.md). Build it with `sdk/fpga-build.ps1 -Npu -NpuVersion 2`.

The [paired FPGA runs](evaluation/npu/reports/npu_p7_board.csv) measured five models at 54 MHz. Arm Vela 5.3.0 estimated U55-32 cycles for the same source models with High End Embedded and Shared SRAM at 500 MHz. A ratio of 1.25 means TinyNPU used 25% more cycles than Vela estimated. The memory systems and clock rates differ.

| Model | TinyNPU cycles | TinyNPU time | Change vs. baseline | U55-32 estimated cycles | Cycle ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visual Wake Words | 945,732 | 17.514 ms | unchanged | 683,885 | 1.38× |
| ResNet8 | 883,310 | 16.358 ms | −2.98% | 705,230 | 1.25× |
| MobileNetV2 | 29,970,216 | 555.004 ms | −0.74% | 22,962,140 | 1.31× |
| EfficientNet-Lite0 | 33,899,647 | 627.771 ms | −0.25% | 28,644,550 | 1.18× |
| Keyword spotting | 332,787 | 6.163 ms | −16.67% | 250,306 | 1.33× |

Each vision result averages two runs per image on three images. Keyword spotting averages three runs per sample on five MFCC inputs. The baseline runs the original vision packages or the P6 all-NPU speech package on the same FPGA. Times cover NPU execution through Softmax and exclude host transfers, feature extraction and CPU input packing.

[FPGA results](evaluation/npu/reports/npu_p7_summary.csv) · [Comparison methodology](docs/npu/v1/npu_vs_u55_32_zh.md) · [ISA and U55 mapping](docs/npu/v1/npu_isa_zh.md#7-arm-ethos-u55-指令对照) · [P0–P7 history](docs/npu/v1/npu_history_zh.md)

## Quick start

You can start with a bare-metal ROM self-test, load a FreeRTOS application over UART, or run inference on TinyNPU. For accelerator development, the same 64-byte command descriptors drive the P7 C11 reference model, the RTL simulator, and the FPGA. This lets you check a new operator on a host before synthesizing hardware.

**Manuals** · [SoC and NPU architecture](docs/architecture_zh.md) · [SoC and NPU manual (PDF)](docs/architecture_zh.pdf) · [TinyNPU v1 index](docs/npu/v1/npu_index_zh.md) · [P7 C11 reference model](docs/npu/v1/npu_c_model_zh.md) · [All documents](docs/)

Run the examples from the repository root. Bash commands target Linux or WSL. Board automation uses Windows PowerShell. The repository includes the [Ibex sources](third_party/ibex/VENDORED.md) and [FreeRTOS kernel](third_party/FreeRTOS-Kernel/).

```bash
git clone https://github.com/lc-may/tiny_npu.git
cd tiny_npu
```

### Run TinyNPU on your computer

Start here to explore the accelerator without an FPGA. You need a C11 compiler available as `cc` and Python 3 with its standard library. The repository includes the weights and commands for the [ped035 detector](evaluation/npu/yolo/ped035/).

```bash
bash dv/run_tn_model.sh
```

The P7 suite checks 104 command lists, 22 opcodes and 236 output tensors. Examples include a 128-command detection graph and an EW subtraction that broadcasts the right operand across height and channels. See the [C model guide](docs/npu/v1/npu_c_model_zh.md) for inputs, trace formats and error codes.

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
    APB -.->|Control and status| NPU["TinyNPU · 32 MAC<br/>Local SRAM<br/>54.66 KiB"]
    AHB -.->|CPU access| MEM["Shared SDRAM<br/>8 MiB"]
    NPU -.->|DMA| MEM
```

Dashed connections depend on the selected FPGA build. The [board wrapper](rtl/fpga/fpga_top.sv) handles clocks, reset, and pins. The [SoC top level](rtl/soc_top.sv) connects the following blocks.

- **CPU and buses.** The [Ibex wrapper](rtl/core/ibex_ahb_cpu.sv) merges instruction and data requests onto a single AHB-Lite master through the [OBI adapter](rtl/interconnect/obi_to_ahb_adapter.sv). The [APB bridge](rtl/interconnect/ahb_to_apb_bridge.sv) handles byte strobes, wait states, and peripheral errors.
- **Peripherals.** The [APB devices](rtl/peripherals/) provide a serial console, a configurable SPI master, GPIO for LEDs and buttons, and a 64-bit machine timer. The timer and UART drive level interrupts on `irq_timer_i` and `irq_fast_i[0]`.
- **Memory.** The CPU boots from on-chip ROM. SRAM holds writable data and can also run downloaded code. Optional execute-in-place (XIP) hardware fetches code from the U2 SPI Flash. The header SPI master is independent of the Flash interface.
- **Acceleration.** In NPU builds, the CPU runs at 27 MHz and TinyNPU and its SDRAM controller run at 54 MHz. A [clock-domain bridge](rtl/npu/v1/tn_bridge.sv) carries CPU requests across the two domains. TinyNPU reads commands, weights, and activations directly from shared SDRAM.
- **TinyNPU local SRAM.** The accelerator has **54.66 KiB** of private SRAM for [activations (32 KiB) and weights (16 KiB)](rtl/npu/v1/tn_operand_cache.sv), [lookup tables (4 KiB)](rtl/npu/v1/tn_route.sv), [3×3 convolution rows (2 KiB)](rtl/npu/v1/tn_dense_rows.sv) and the [Softmax table (672 B)](rtl/npu/v1/tn_softmax.sv). These buffers sit outside the CPU address map. The total excludes DMA buffers, queues and global average pooling accumulators.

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

See the [register map](docs/memory_map.md), [RTL address definitions](rtl/soc_pkg.sv), [firmware addresses](sdk/include/soc_map.h), and [TinyNPU memory layout](docs/npu/v1/npu_config_zh.md). Writes to ROM and accesses to unmapped regions produce a two-cycle AHB-Lite error response.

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

The [accelerator](docs/npu/v1/npu_design_zh.md) uses 32 multiply-accumulate lanes. Tensors use NHWC layout with channels padded to groups of four. Weights are packed by groups of four output channels. Per-channel bias, multiplier, and shift records control integer requantization.

| Operator family | Operations |
| --- | --- |
| Convolution and projection | `CONV3`, `PW`, `DW`, `DW5`, `DENSE3`, `FC` |
| Arithmetic and activation | `ADD`, `MUL`, `RELU6`, `SILU`, `LUT`, `EW` |
| Pooling and reduction | `GAP`, `MAX5`, `MAXPOOL`, `AVGPOOL`, `SOFTMAX` |
| Tensor layout | `UP2`, `CONCAT`, `SLICE`, `IM2COL3` |
| Bilinear resize | `BILINEAR2` for asymmetric 2× interpolation |

The [ISA guide](docs/npu/v1/npu_isa_zh.md) maps all 22 opcodes to C implementations and describes channel views, broadcast masks and rectangular windows. Eligible convolutions can add a residual, clip and apply SiLU in that order. The [compiler](docs/npu/v1/npu_toolchain_zh.md) can split a residual when preserving prefetch saves cycles. It also removes eligible tensor copies and packs single-channel inputs.

### Develop and verify an operator

The [P7 C API](tools/tinynpu/v1/tn_model.h) uses one execution model. Initialize it with `tn_model model = {ram, sizeof ram};` for an 8 MiB byte array. Check a descriptor with `tn_model_check(&d)` or obtain its buffer sizes with `tn_model_layout(&d, &sizes)`. Both calls use the current hardware rules without a profile argument.

1. Define the operation in the [shared ABI header](sdk/include/tiny_npu_ops.h). Implement validation, buffer sizes, and arithmetic in the [C11 model](tools/tinynpu/v1/tn_model.c). Use `tn_model_step` for a single operation or `tn_model_run` to capture a sequence of intermediate tensors.
2. Add known answers to the [C tests](dv/tb_tn_model.c) and packed inputs to the [vector generator](dv/tn_model_vectors.py). Run `bash dv/run_tn_model.sh`.
3. Implement the corresponding [accelerator RTL](rtl/npu/v1/). Run the command below to compare each tensor, status, index, and DMA word count against the C model.
4. Run the [FPGA test](#run-the-tinynpu-board-suite) with the same inputs and read back the outputs. Use RTL or board counters for performance measurements. The C model is functional and does not predict clock cycles.

```bash
bash dv/run_tn_model.sh --rtl
```

The RTL test needs Icarus Verilog, Verilator 5, a host C/C++ toolchain, Make, and Python 3. It uses the [BL4 controller](rtl/memory/tn_sdram_bl4.sv) by default. Set `TN_STREAM=0` to exercise the DMA interface with variable response latency.

FPGA builds with SDRAM and the CPU-only SDRAM test use [prepare_sdram.py](fpga/prepare_sdram.py) to stage the Sipeed NESTang controller and PLL sources. The script looks in `../examples` or the directory named by `SIPEED_EXAMPLES`. If the files are absent, it downloads a pinned revision and checks the source hashes.

### Compile and run a network

The [ONNX compiler](tools/tinynpu/v1/pipeline.py) takes a static batch-one FP32 graph and representative inputs. It calibrates activations, quantizes weights and plans SDRAM use. The package contains `model.cmd` for the NPU or `model.hybrid` for a CPU/NPU plan, plus the parameter files and input layout. The [SDK](sdk/Makefile) builds the Ibex firmware that runs the package. The [compiler module guide](docs/npu/v1/npu_toolchain_zh.md#2-全流程与各层接口) maps each step to its source.

To try the compiler with a small residual classifier, use a Python 3.12 environment and a fresh output directory.

```bash
python3.12 -m venv ~/venvs/tinynpu
source ~/venvs/tinynpu/bin/activate
python -m pip install -r tools/tinynpu/v1/requirements.txt
python -m tools.tinynpu.selftest --out work/classifier --rtl
```

The [usage guide](tools/tinynpu/v1/README.md) includes a runnable example, [all command-line options](tools/tinynpu/v1/README.md#命令行参数), and the [Python API](tools/tinynpu/v1/README.md#python-接口). The [compiler design guide](docs/npu/v1/npu_toolchain_zh.md#22-从-10-个-onnx-节点到-6-条指令) traces this classifier from 10 ONNX nodes to six TinyNPU instructions. The [public model application](sdk/app/u55_models/README.md) provides a separate path for Visual Wake Words, ResNet8, MobileNetV2, EfficientNet-Lite0, and keyword spotting. It uses Vela to check Ethos-U55 compatibility and converts the original quantized TFLite models to TinyNPU's own command format.

## FPGA implementation

The target device is the **Gowin GW2AR-LV18QN88C8/I7**. Select a hardware configuration before building firmware or choosing a board test.

| Build entry | Hardware and intended use |
| --- | --- |
| [`fpga/build.tcl`](fpga/build.tcl) | Base SoC with the bare-metal ROM self-test |
| `sdk/fpga-build.ps1` | SDK boot ROM with UART loading and Flash XIP |
| `sdk/fpga-build.ps1 -Sdram` | XIP plus 8 MiB of SDRAM |
| [`sdk/fpga-build.ps1 -Npu`](sdk/fpga-build.ps1) | XIP, 8 MiB SDRAM, 32 MAC lanes and all 22 opcodes. Uses [build_npu.tcl](fpga/build_npu.tcl) |

The [configuration guide](docs/npu/v1/npu_config_zh.md) describes the hardware and memory layout. The compiler emits a pure NPU program by default. Add `--hybrid` for supported CPU fallback operators. Both use `fpga/npu/impl/pnr/tangnano20k_npu.fs`.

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

First run `bash dv/run_tn_model.sh --rtl` in WSL to create the test plan and reference tensors. Then run the following in PowerShell. This temporarily replaces the running FPGA configuration and overwrites the SDRAM test buffers.

```powershell
.\sdk\fpga-build.ps1 -Npu
.\sdk\fpga-build.ps1 -Npu -CheckOnly
.\sdk\yolo-board.ps1 -Npu -Suite tn_model_p7 -Port COM27
wsl.exe -d Ubuntu2204 -- python3 -B -m dv.tn_model_vectors --board
```

The final command compares saved board data with the reference and writes `work/p1/tn_model_p7/results.csv`. The [board test guide](docs/npu/v1/npu_usage_zh.md) explains firmware loading and the [verification guide](docs/npu/v1/npu_verification_zh.md) covers the full model and window suites.

## Verification

| Command | What it checks |
| --- | --- |
| [`bash dv/run_regression.sh`](dv/run_regression.sh) | Base SoC regression, including randomized bus traffic, protocol assertions, Ibex firmware, and ROM image consistency |
| [`bash dv/run_ibex_sim.sh`](dv/run_ibex_sim.sh) | Seven Ibex runs covering interrupts, traps, SPI, bad boot frames, and UART loading of FreeRTOS |
| [`bash dv/run_sva_mutants.sh`](dv/run_sva_mutants.sh) | Whether the bus assertions catch deliberately injected RTL faults |
| [`bash dv/run_xip.sh`](dv/run_xip.sh) | Flash image rejection, XIP instruction fetch, and FreeRTOS startup |
| [`bash dv/run_sdram.sh`](dv/run_sdram.sh) | Memory arbitration, masks, refresh, and strided DMA |
| [`bash dv/run_tn_mac.sh`](dv/run_tn_mac.sh) | 32-lane MAC array, including Gowin primitives when `GOWIN_PRIM` points to `prim_sim.v` |
| [`bash dv/run_hybrid_runtime.sh`](dv/run_hybrid_runtime.sh) | Host-side CPU kernels, plan validation, timeouts, and NPU error propagation |
| [`bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) | Compare every tensor and DMA word count against the standalone C11 reference |
| [`bash dv/run_p6.sh`](dv/run_p6.sh) | Windows, fusion, channel views, broadcasts and ONNX cases on the current RTL |
| [`bash dv/run_p7.sh`](dv/run_p7.sh) | Compiler rewrites, packing and scheduling on the same core. Add `--models` after [preparing model inputs](docs/npu/v1/npu_verification_zh.md) |

### Recorded FPGA and simulation results

The complete SoC uses **19,064 logic units, 6,817 registers, 46/46 BSRAMs and 18.75 DSPs**. Gowin reports 0.105 ns minimum setup slack at the required clocks. See [routed resources](evaluation/npu/reports/npu_p6_resources.csv), [window and fusion measurements](evaluation/npu/reports/npu_p6_board.csv), and the [241-run software evaluation](evaluation/npu/reports/npu_p7_board.csv). Earlier revisions and comparisons are indexed in the [history](docs/npu/v1/npu_history_zh.md).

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
| [`tools/tinynpu/v1/`](tools/tinynpu/v1/) | C11 reference model, ONNX compiler, quantization, and package verification |
| [`evaluation/npu/`](evaluation/npu/) | Model fixtures, operator studies, FPGA measurements, and archived reports |
| [`third_party/`](third_party/) | Vendored Ibex and FreeRTOS sources with their licenses |
| [`docs/`](docs/) | Hardware and software manuals, diagrams, and verification guides |

A fresh checkout can start without `work/`. Scripts create it for generated vectors, simulation logs, downloaded datasets, and board captures. Git ignores it along with `sdk/out/` and generated FPGA build products. Back up original models, training checkpoints, and board captures before cleaning local files. Published results live in [`evaluation/npu/reports/`](evaluation/npu/reports/README.md).

## Documentation

Browse the [documentation directory](docs/) and [architecture diagrams](docs/figures/). The language column identifies the original language of each guide.

### SoC and firmware

| Guide | Language | Topics |
| --- | --- | --- |
| [SoC and NPU architecture](docs/architecture_zh.md) · [PDF](docs/architecture_zh.pdf) · [Offline HTML](docs/architecture_zh.html) | Chinese | Board connections, RTL, boot sequence, FreeRTOS, Flash XIP, and build flow |
| [Memory map and registers](docs/memory_map.md) | Indonesian | Address decoding, register fields, interrupts, and bus errors |
| [UART boot protocol](docs/boot_protocol.md) | Indonesian | Frame layout, CRC, loader responses, and SRAM limits |
| [AHB-Lite to APB4 simulation](docs/ahb_bridge_simulation.md) | Indonesian | Icarus testbench, bridge timing, failure cases, and waveforms |
| [SDK guide](sdk/README.md) | Chinese | Toolchain setup, firmware targets, serial downloads, and Flash layout |

### TinyNPU and model deployment

| Guide | Language | Topics |
| --- | --- | --- |
| [TinyNPU v2 development status](docs/npu/v2/README.md) · [Design plan](npu/md/README.md) | Chinese | ISA comparison, performance targets and validation requirements |
| [TinyNPU v1 documentation index](docs/npu/v1/npu_index_zh.md) | Chinese | Reading order and source entry points |
| [Hardware design](docs/npu/v1/npu_design_zh.md) | Chinese | Clock domains, dispatch, DMA, MAC array, caches, and postprocessing |
| [Configuration and ABI](docs/npu/v1/npu_config_zh.md) | Chinese | Build variants, registers, descriptors, tensor layout, and quantization |
| [TinyNPU v1 instruction set](docs/npu/v1/npu_isa_zh.md) | Chinese | Opcode encodings, operands, integer arithmetic, and a worked C model example |
| [TinyNPU vs. Arm Ethos-U55 ISA comparison](docs/npu/v1/npu_isa_zh.md#7-arm-ethos-u55-指令对照) | Chinese | TinyNPU opcodes and their closest U55 operations, with [Vela command counts](evaluation/npu/reports/npu_isa_u55_32.csv) |
| [P7 C11 reference model](docs/npu/v1/npu_c_model_zh.md) | Chinese | Single operators, command lists, traces, and hardware comparisons |
| [Usage guide](docs/npu/v1/npu_usage_zh.md) | Chinese | SDK calls, tiling, model preparation, simulation, and board tests |
| [Verification guide](docs/npu/v1/npu_verification_zh.md) | Chinese | Directed tests, full-pipeline regression, timing, and board evidence |
| [P0–P7 history](docs/npu/v1/npu_history_zh.md) | Chinese | Hardware changes, paired software results and archived board logs |
| [ONNX compiler usage](tools/tinynpu/v1/README.md) | Chinese | Quick start, CLI parameters, Python API, reports, and troubleshooting |
| [Compiler design and deployment](docs/npu/v1/npu_toolchain_zh.md) | Chinese | Graph lowering, quantization, instruction encoding, memory allocation, and firmware integration |
| [Hybrid CPU/NPU runtime](docs/npu/v1/npu_hybrid_zh.md) | Chinese | Graph partitioning, CPU kernels, shared buffers, and TNHY plans |
| [Public model porting](docs/npu/v1/npu_u55_models_zh.md) · [SDK application](sdk/app/u55_models/README.md) | Chinese | Quantized TFLite models, Vela checks, conversion, and FPGA inference |
| [TinyNPU vs. Arm Ethos-U55-32](docs/npu/v1/npu_vs_u55_32_zh.md) | Chinese | Five models on the current hardware, operator coverage and U55-32 Vela estimates |
| [Evaluation archive](evaluation/npu/reports/README.md) | Chinese | CSV results, raw UART records, and experiment reports |

## License

This project builds on the [Tang Nano 20K Ibex SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139) by Alphonsus Aditya Putera Wahyudi.

Copyright 2026 Alphonsus Aditya Putera Wahyudi.

The original project code is licensed under [Apache 2.0](LICENSE). The vendored [lowRISC Ibex](third_party/ibex/VENDORED.md) sources retain their [Apache 2.0 license](third_party/ibex/LICENSE). The FreeRTOS kernel retains its [MIT license](third_party/FreeRTOS-Kernel/LICENSE.md).
