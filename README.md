# TinyNPU v2 on Tang Nano 20K

[![Base SoC regression](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml/badge.svg?branch=feature%2Fnpu-v2)](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml?query=branch%3Afeature%2Fnpu-v2)

This branch pairs a **27 MHz Ibex RV32IMC** CPU with a **54 MHz, 32-lane INT8 accelerator** on the Sipeed Tang Nano 20K. The compiler, C11 model, SystemVerilog RTL and board firmware all use the TinyNPU v2.0 command stream. The [P2 FPGA build](fpga/build_npu_v2.tcl) boots from UART into SRAM with Flash XIP disabled. The CPU and NPU share 8 MiB of SDRAM.

**33 of 55 ESP-DL files** ran as complete graphs on the C model, BL4 RTL simulation and FPGA. The NPU's on-chip storage is bounded at **31,337 bytes**, including registers. Compared with the [original 31-file baseline](docs/npu/v2/espdl_board_zh.md), the same inputs now take **22.93% fewer FPGA cycles** in total, with identical outputs.

[Architecture](#architecture) · [ESP-DL comparison](#esp-dl-comparison) · [Quick start](#quick-start) · [FPGA implementation](#fpga-implementation) · [Memory map](#memory-map) · [U55-32 estimates](#tinynpu-vs-arm-ethos-u55-32) · [Verification](#verification) · [Documentation](#documentation)

中文资料 · [v2 架构与验证](docs/npu/v2/README.md) · [指令集](docs/npu/v2/isa_zh.md) · [ESP-DL 转换工具](tools/tinynpu/v2/espdl/README.md) · [逐模型实板对照](docs/npu/v2/espdl_p2_board_zh.md) · [优化与未支持模型](docs/npu/v2/espdl_p2_zh.md)

## Architecture

```mermaid
flowchart TB
    subgraph CPU_DOMAIN["CPU and peripherals · 27 MHz"]
        CPU["Ibex RV32IMC"] --> OBI["OBI to AHB-Lite"]
        OBI --> AHB["32-bit AHB-Lite"]
        AHB --> ROM["32 KiB boot ROM"]
        AHB --> RAM["32 KiB CPU SRAM"]
        AHB --> APB["AHB-Lite to APB4"]
        APB --> IO["UART · SPI · GPIO · Timer"]
    end
    AHB -->|CPU memory access| CDC["Shared clock-domain bridge"]
    APB -->|NPU registers| CDC
    subgraph NPU_DOMAIN["TinyNPU v2 and memory controller · 54 MHz"]
        CSR["Control and counters"] --> DIS["Command fetch and dispatch"]
        DIS -->|LAUNCH| ENG["Compute engine · 32 INT8 MAC lanes"]
        ENG <--> BUF["Banked operands and row buffers"]
        DIS -->|Command reads| DMA["Shared NPU DMA"]
        ENG <-->|Tensor and parameter traffic| DMA
        DMA <--> ARB["CPU and DMA arbiter"]
        ARB <--> CTRL["BL4 SDRAM controller"]
    end
    CDC -->|Control and status| CSR
    CDC <-->|CPU reads and writes| ARB
    CTRL <--> MEM["8 MiB shared SDRAM"]
```

The [board wrapper](rtl/fpga/fpga_top.sv) generates the two clocks. In [soc_top](rtl/soc_top.sv), CPU accesses to SDRAM and the NPU registers cross the same [clock-domain bridge](rtl/npu/v1/tn_bridge.sv). [The arbiter](rtl/memory/ahb_sdram.sv) schedules CPU requests and DMA against one [burst-length-four controller](rtl/memory/tn_sdram_bl4.sv).

The CPU loads a package, submits the stream and polls for completion. All 33 verified ESP-DL graphs execute on the NPU without CPU fallback. For YOLO11n 320, the [compiler](tools/tinynpu/v2/espdl/attention.py) lowers each attention head to two dynamic matrix multiplies, row-wise Softmax and layout operations.

### TinyNPU

1. **Submit.** [`tn2_submit(list, words)`](sdk/npu/v2/tn2_submit.c) writes a 64-byte-aligned SDRAM address and a **32-bit word count** to APB. The count includes the final `END`. The stream holds up to 16,384 words and 1,024 launches.
2. **Decode.** [`op_dispatch`](rtl/npu/v2/frontend/op_dispatch.sv) fetches up to 16 words at a time. `SET24` and `SET32` update fields D1–D15, which persist between launches within one submission. `LAUNCH` supplies D0 and starts one of 22 operations. The next launch waits for execution and writeback to finish.
3. **Execute.** The [compute engine](rtl/npu/v2/compute/tn_engine.sv) overlaps eligible operand prefetch and writeback with computation. The [MAC array](rtl/npu/v2/compute/tn_mac.sv) pairs 32 multipliers with 16 accumulators covering four pixels by four output channels. It sign-extends each 30-bit sum to INT32 before adding bias. Tensors normally use NHWC with channels padded to multiples of four. Weights are packed in groups of four output channels. [Requantization](rtl/npu/v2/compute/tn_quant.sv) supports per-channel scaling, including Q31 high multiplication, and Q16 residual addition.
4. **Measure.** [The NPU top level](rtl/npu/v2/top/apb_tiny_npu.sv) shares one DMA channel between command fetch and execution. Total cycles equal fetch/decode cycles plus execution cycles plus one validation cycle per successful launch. Execution includes data stalls. DMA word counters exclude command fetches.

| Operation family | Base operations | v2 examples |
| --- | --- | --- |
| Convolution and projection | `CONV3`, `PW`, `DW`, `DW5`, `DENSE3`, `FC` | RGB first layer, depthwise row prefetch, runtime PW weights |
| Arithmetic and activation | `ADD`, `MUL`, `RELU6` (clip), `SILU`, `LUT`, `EW` | Fused residuals and byte lookups, per-channel PReLU via 1×1 DW |
| Pooling and reduction | `GAP`, `MAX5`, `MAXPOOL`, `AVGPOOL`, `SOFTMAX` | Scaled spatial sum and mean, row-wise Softmax |
| Layout and resize | `UP2`, `CONCAT`, `SLICE`, `IM2COL3`, `BILINEAR2` | Channel views, packed matrix rearrangement, 2× resize |

The [v2 ISA](docs/npu/v2/isa_zh.md) uses operation-specific fields for these extensions. Use the compiler, firmware and RTL from the same revision. Earlier bitstreams also report ABI `0x544e0200` but lack the P0–P2 extensions. [Bounded W8A16 projections](tools/tinynpu/v2/graph/w8a16.py) use ten INT8 operations. Native INT16 MACs and general INT16 graph execution are unsupported.

### On-chip memory

The [operand cache](rtl/npu/v2/compute/tn_operand_cache.sv) holds **16 KiB of activations and 8 KiB of weights**. A [2 KiB row buffer](rtl/npu/v2/compute/tn_dense_rows.sv) supports dense convolution. Standalone lookup and Softmax operations reuse a weight bank. Fused lookups reuse the row buffer.

The **26 KiB** above describes the three main buffers. The [routed P2 storage bound](evaluation/npu/v2/reports/v2_opt_p2_resources.csv) counts whole memory primitives and all NPU registers, including control and pipeline state.

| NPU resources | Accounting | Upper bound |
| --- | ---: | ---: |
| Block RAM | 13 × 2,304 B | 29,952 B |
| Distributed RAM | 102 × 8 B | 816 B |
| Registers | 4,551 bits, rounded up | 569 B |
| **Total** | **663 B below 32,000 B** | **31,337 B** |

The CPU ROM, CPU SRAM, Ibex register file and shared SDRAM are outside this NPU budget.

## ESP-DL comparison

The [converter](tools/tinynpu/v2/espdl/README.md) reads quantized `.espdl` and `.dl` files directly. Of the 55 files in the [pinned ESP-DL source tree](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models), **17 P4 and 16 S3 exports** passed all three stages. Each file ran once with one sample. All 1,215,560 output bytes read back from the FPGA matched the C model. The largest difference between RTL and FPGA cycle counts for any one file was **0.01167%**.

### Latency by model

**All times are in milliseconds.** The two TinyNPU columns use the actual P4 and S3 export files on the same 54 MHz FPGA. Each ESP column shows Espressif's published `model(ms)` followed by **TinyNPU time ÷ ESP time**. A ratio below 1 means TinyNPU took less time and is shown in bold. S31 uses the P4 file. ImageNet lists multi-core first and single-core second. A dash means no matching measurement.

| Model | TinyNPU on P4 file | ESP32-P4 (ratio) | ESP32-S31 (ratio) | TinyNPU on S3 file | ESP32-S3 (ratio) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 0.5 · gesture | 56.056 | 23.8 (2.355×) | 43 (1.304×) | 55.586 | **69.2 (0.803×)** |
| MobileNetV2 · ImageNet | 387.124 | 125.1 (3.095×)<br>164.6 (2.352×) | 302.1 (1.281×)<br>292.2 (1.325×) | 389.320 | **389.7 (0.999×)**<br>**437.9 (0.889×)** |
| YOLO11n 320 · COCO | 1343.668 | 312.5 (4.300×) | 529.9 (2.536×) | 1343.669 | 961.5 (1.397×) |
| Pico · pedestrian | 122.155 | 45.9 (2.661×) | 75.8 (1.612×) | 122.155 | 113.3 (1.078×) |
| OSNet · person ReID | 169.607 | 36.9 (4.596×) | 63.6 (2.667×) | 169.607 | 102.5 (1.655×) |
| PP-OCRv6 · recognition | 234.872 | 77.6 (3.027×) | — | — | — |
| MSR · face proposals | 27.765 | 12.4 (2.239×) | 19 (1.461×) | 27.765 | **32.5 (0.854×)** |
| MNP · face refinement | 6.900 | 2.3 (3.000×) | 3.5 (1.971×) | 6.904 | 5.9 (1.170×) |
| MBF · face features | 573.674 | 146.2 (3.924×) | 277.1 (2.070×) | 573.667 | 464.7 (1.234×) |
| MFN · face features | 341.917 | 81.5 (4.195×) | 155 (2.206×) | 341.893 | 252.1 (1.356×) |
| ESPDet 224 · cat | 143.179 | 45.4 (3.154×) | 79.4 (1.803×) | 141.773 | 120.3 (1.178×) |
| ESPDet 416 · cat | 559.388 | 174.1 (3.213×) | 277 (2.019×) | 553.407 | 418.4 (1.323×) |
| ESPDet 224 · dog | 143.215 | 45.4 (3.155×) | 79.8 (1.795×) | 144.650 | 121 (1.195×) |
| ESPDet 416 · dog | 559.387 | 177.2 (3.157×) | 280.7 (1.993×) | 601.764 | 422.7 (1.424×) |
| ESPDet 224 · face | 162.646 | 47.2 (3.446×) | 85 (1.913×) | 162.646 | 129.4 (1.257×) |
| ESPDet 416 · face | 596.337 | 176.9 (3.371×) | 281.2 (2.121×) | 598.747 | 422.1 (1.418×) |
| ESPDet 224 · hand | 139.205 | 45.3 (3.073×) | 79.2 (1.758×) | 139.205 | 120.1 (1.159×) |

TinyNPU time is the FPGA cycle counter divided by 54,000 cycles/ms. It covers command fetch and execution. It excludes host preprocessing, UART transfer, readback, box decoding and NMS. MSR generates face proposals and MNP runs once per candidate. The OCR measurement covers one cropped text line.

### What the measurements show

The 33 FPGA runs match **52 of 85 published settings**. TinyNPU took less time in four settings, all on S3. Each setting has equal weight in its platform median. S31 and the two ImageNet modes reuse existing FPGA measurements.

| ESP target | ESP CPU | Matched settings | Median TinyNPU / ESP | TinyNPU faster |
| --- | ---: | ---: | ---: | ---: |
| ESP32-P4 | 400 MHz | 18 | 3.154× | 0 |
| ESP32-S31 | 320 MHz | 17 | 1.913× | 0 |
| ESP32-S3 | 240 MHz | 17 | 1.195× | 4 |

- **MobileNetV2.** The S3 gesture model took 55.586 ms on TinyNPU and 69.2 ms on ESP32-S3. ImageNet was within 0.1% of the S3 multi-core time. A single run cannot establish a repeatable lead at that margin.
- **YOLO11n 320.** In the P4 [RTL instruction profile](evaluation/npu/v2/reports/v2_opt_dv_profile.csv), dense 3×3 convolutions account for 40.33% of cycles, concatenation and slicing for 19.24%, and standalone LUTs for 17.39%. The four dynamic PW launches and two row-wise Softmax launches together account for 0.72%. Matrix rearrangement is counted under the operations that perform it.
- **Progress on the same inputs.** Across the 31 files supported before [P0](docs/npu/v2/espdl_p0_zh.md), [P1](docs/npu/v2/espdl_p1_zh.md) and [P2](docs/npu/v2/espdl_p2_zh.md), total FPGA cycles fell from 578,215,835 to 445,635,954 (**22.93%**). Output hashes stayed identical. The two new YOLO11n exports are excluded from this comparison.

**Numerical scope.** The C model, RTL and FPGA implement TinyNPU rounding. Against a separate NumPy model of ESP rounding, all 16 S3 samples matched exactly. All 17 P4 samples had some differing codes. P4 rounds ties to even where some TinyNPU operations round them away from zero. For example, P4 YOLO11n 320 differed at 163,430 of 302,400 codes, with a highest-score box IoU of 0.922436. Both ImageNet samples preserved the top class and OCR preserved the decoded text. These sample checks do not establish accuracy or mAP on a dataset. The ESP times come from published results on different hardware and memory systems.

**Coverage limits.** The [22 rejected exports](docs/npu/v2/espdl_p2_zh.md#还未转换的-22-份文件) include eight larger YOLO11 graphs, four YOLO26 graphs, three OCR graphs, two TDNNs, three DOAnet graphs and two LT-DETRv2 graphs. Major gaps include spatial tiling, wider activations, recurrent state and dynamic sampling. Unsupported graphs fail conversion explicitly.

[FPGA cycles and logs](docs/npu/v2/espdl_p2_board_zh.md) · [55 conversion results](evaluation/npu/v2/reports/v2_opt_results.csv) · [52 matched settings and original sources](evaluation/npu/v2/reports/v2_opt_compare.csv) · [Sample outputs](evaluation/npu/v2/reports/v2_opt_semantics.csv) · [Published metrics and methodology](docs/npu/v2/espdl_public_zh.md)

### 32 and 64 MAC at the same clock

The [64 MAC experiment](evaluation/npu/v2/mac64/README.md) replays the 17 P4 exports with two isolated RTL variants. Expanding the array and doubling activation SRAM from 16 to 32 KiB reduced total simulated cycles from 300.62 M to 256.72 M, or **17.1% higher throughput** at equal frequency. The FPGA build still uses 32 MAC. Both variants passed C and RTL checks. FPGA validation and ASIC timing remain open.

Download and open the standalone HTML files locally to explore [clock scaling from board cycles](evaluation/npu/v2/tinynpu-v2-frequency.html) or [MAC and SRAM scaling from RTL cycles](evaluation/npu/v2/mac64/index.html). The 320 MHz setting is a projection.

## Quick start

Use the repository root in Linux or WSL. A checkout includes [Ibex](third_party/ibex/VENDORED.md), [FreeRTOS](third_party/FreeRTOS-Kernel/) and the archived measurements. Generated packages, downloaded models and local captures go under `work/`.

```bash
git clone --branch feature/npu-v2 https://github.com/lc-may/tiny_npu.git
cd tiny_npu
```

### Check the C model and simulate the RTL

Use Python 3.10 or later, a C11 compiler named `cc`, G++, GNU Make and Verilator 5. These checks run without an FPGA or external models.

```bash
python3 -B -m tools.tinynpu.v2.isa.selftest
python3 -B -m dv.npu.v2.suite prepare boundary v2_quickstart
bash dv/npu/v2/run.sh v2_quickstart
```

Expect eight ISA tests and 15 C/RTL cases, including malformed streams and recovery. The preparation step creates `work/p1/v2_quickstart/` once. To repeat the simulation, rerun only the last command. The [C model](tools/tinynpu/v2/cmodel/tn2_model.h) computes the expected results and DMA counts. Cycle measurements come from simulation or the board.

### Convert one ESP-DL model

This example obtains the P4 MNP face refinement model and an example image from the same revision used above. If you already have that checkout, set `UP` to its root and skip the three Git commands. Use a fresh output directory.

```bash
python3 -m venv work/venv
source work/venv/bin/activate
python -m pip install -r tools/tinynpu/v2/espdl/requirements.txt
export OPENBLAS_NUM_THREADS=1
UP=work/espdl/upstream
git clone --filter=blob:none --no-checkout https://github.com/espressif/esp-dl.git "$UP"
git -C "$UP" sparse-checkout set models examples esp-dl/vision esp-dl/fbs_loader
git -C "$UP" checkout --detach 11edaa0007937e5a5173cc5d16f1caf828111c52

MODEL="$UP/models/human_face_detect/models/p4/human_face_detect_mnp_s8_v1.espdl"
python -B -m tools.tinynpu.v2 espdl "$MODEL" --example-root "$UP" --out work/p1/v2_demo_mnp
python -B -m tools.tinynpu.v2 inspect work/p1/v2_demo_mnp
bash dv/npu/v2/run.sh v2_demo_mnp
```

The [converter](tools/tinynpu/v2/espdl/README.md) preserves quantized weights and exponents, repacks tensors, emits the stream and checks a sample with the C model. The package includes `model.cmd`, parameters, `manifest.json`, a board `plan.json` and reference outputs. This example produces **23 launches in 185 words**. The simulation checks 120,596 tensor bytes in 372,602 cycles. The separate ESP rounding check reports 15 differing codes out of 16 for this P4 sample.

For your own unencrypted EDL1/EDL2 file, use `--input sample.npy --target p4` or `--target s3` with a quantized INT8 sample in the model's logical layout. The [v2 command-line tool](tools/tinynpu/v2/__main__.py) also supports `compile` for static FP32 ONNX with calibration and `convert` for pure-NPU v1 packages. See [v2 code generation](docs/npu/v2/codegen_zh.md) and the [full ESP-DL reproduction steps](docs/npu/v2/espdl_p2_zh.md#复现与审计).

## FPGA implementation

The target device is the **Gowin GW2AR-LV18QN88C8/I7**. Select the FPGA build explicitly. The `-Npu` switch alone selects v1.

| Build from the repository root | Configuration | ROM under `sdk/out/` |
| --- | --- | --- |
| [`sdk/fpga-build.ps1 -Npu -NpuVersion 2`](fpga/build_npu_v2.tcl) | **TinyNPU v2**, 8 MiB SDRAM, UART boot | `boot_uart.hex` |
| [`sdk/fpga-build.ps1 -Npu`](fpga/build_npu.tcl) | TinyNPU v1, 8 MiB SDRAM, Flash XIP and UART | `boot.hex` |
| [`sdk/fpga-build.ps1 -Sdram`](fpga/build_sdram.tcl) | SDRAM, Flash XIP and UART | `boot.hex` |
| [`sdk/fpga-build.ps1`](fpga/build_xip.tcl) | Flash XIP and UART | `boot.hex` |
| [`fpga/build.tcl`](fpga/build.tcl) | Base SoC with ROM self-test | `firmware.hex` |

### Run the TinyNPU board suite

The Windows scripts expect WSL `Ubuntu2204`, the `riscv64-unknown-elf-` toolchain with RV32IMC support, and Gowin IDE and Programmer under `../Gowin_V1.9.11.03_Education_x64`. [SDRAM preparation](fpga/prepare_sdram.py) checks `SIPEED_EXAMPLES` or `../examples` and can fetch pinned sources. See the [SDK setup](sdk/README.md) for paths.

After simulating the MNP example, close other serial and JTAG clients, replace `COM27` with the board port and run in PowerShell. Use `v2_quickstart` in place of `v2_demo_mnp` for the boundary suite.

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2 -CheckOnly
.\dv\npu\v2\regression.ps1 -Suite v2_demo_mnp -Port COM27 -ResumeAfterDV
```

[The board script](dv/npu/v2/regression.ps1) verifies the simulation signature, loads `fpga/npu_v2/impl/pnr/tangnano20k_npu_v2.fs` into volatile FPGA SRAM over JTAG, transfers the `tn2test` firmware over UART and runs the same package. It replaces the running FPGA configuration and test buffers, leaving Flash unchanged. Omitting `-ResumeAfterDV` runs C/RTL simulation first. Use a new suite name for experiments because a successful run writes [reports](evaluation/npu/v2/reports/) under that name.

### Routed P2 resources

| Whole SoC | Logic | Registers | CLS | BSRAM | RAM16 | DSP | Setup | Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [P2 UART](evaluation/npu/v2/reports/v2_opt_p2_resources.csv) | 19,767 | 6,678 | 10,204 / 10,368 | 30 / 46 | 126 / 128 | 18.75 / 24 | +0.030 ns | +0.256 ns |
| [P2 XIP experiment](evaluation/npu/v2/reports/v2_opt_p2_xip_resources.csv) | 19,680 | 6,721 | 10,192 / 10,368 | 30 / 46 | 126 / 128 | 18.75 / 24 | +0.229 ns | +0.074 ns |

Removing Flash XIP freed six pins and 43 registers. The new placement used 12 more CLS, leaving 164 free. Both clocks met their constraints. Setup margin is small and Gowin warns about general routing for `clk_27m_d` (PR1014). Rerun [timing and resource checks](sdk/fpga-build.ps1) after design changes. These checks cover internal clocks only.

## Firmware and boot

The [v2 boot ROM](sdk/boot/main.c) uses `SDK_UART_ONLY`. On reset it enters the serial loader regardless of S2 and prints `BOOT` at 115200 baud, 8N1. The loader checks the destination, entry point and CRC-32. The application occupies the lower 28 KiB of CPU SRAM, with the upper 4 KiB reserved for the loader. The board test switches to 500000 baud for bulk transfers. After power loss, reload the volatile configuration and application.

The [SDK](sdk/README.md) also supports the base ROM self-test, a FreeRTOS SRAM application and XIP-capable builds. See [the original setup instructions](https://github.com/lc-may/tiny_npu/blob/914cbeff72c391d6d04dfd51f2ce4428d55fee01/README.md#fpga-implementation) for those configurations and the v1 board suite. On XIP builds, S2 forces UART loading at reset. The external SPI master is independent of the Flash controller and remains available in v2.

## Memory map

| CPU address range, inclusive | Size | Interface | Function |
| --- | ---: | --- | --- |
| `0x0000_0000–0x0000_7FFF` | 32 KiB | AHB-Lite | Boot ROM, reset entry at `0x0000_0080` |
| `0x1000_0000–0x103F_FFFF` | 4 MiB | AHB-Lite | **Unmapped in v2**. Read-only Flash window in XIP builds |
| `0x2000_0000–0x2000_7FFF` | 32 KiB | AHB-Lite | On-chip SRAM |
| `0x3000_0000–0x307F_FFFF` | 8 MiB | AHB-Lite | SDRAM shared by the CPU and NPU |
| `0x4000_0000–0x4000_0FFF` | 4 KiB | APB4 | UART |
| `0x4000_1000–0x4000_1FFF` | 4 KiB | APB4 | SPI master |
| `0x4000_2000–0x4000_2FFF` | 4 KiB | APB4 | GPIO |
| `0x4000_3000–0x4000_3FFF` | 4 KiB | APB4 | Timer, `mtime` and `mtimecmp` |
| `0x4000_4000–0x4000_4FFF` | 4 KiB | APB4 | Reserved for SYSCTRL |
| `0x4000_5000–0x4000_5FFF` | 4 KiB | APB4 | TinyNPU control, status and counters |

The [SDRAM layout](tools/tinynpu/v1/abi.py) reserves three 1,310,720-byte tensor slots, a command region at `0x3075_0000–0x3075_FFFF` and ten 64 KiB scratch slots. The optional second parameter bank overlaps the tail of slot C. Use the addresses in `plan.json`. Reads, writes and instruction fetches in the old Flash window receive a two-cycle AHB error on v2.

[RTL address decoder](rtl/soc_pkg.sv) · [Firmware addresses](sdk/include/soc_map.h) · [v2 APB register map](docs/npu/v2/isa_zh.md#2-提交与计数) · [UART protocol](docs/boot_protocol.md)

## TinyNPU vs. Arm Ethos-U55-32

These are **earlier v2 compact-build results** from a separate benchmark. They compare mean FPGA cycles at 54 MHz with Arm Vela 5.3.0 estimates for the same source models. The ESP-DL P2 measurements above use different packages and a newer bitstream. The U55 columns come exclusively from the Vela cost model.

| Model | Runs | TinyNPU mean cycles | U55-32 Deep | U55-32 High End |
| --- | ---: | ---: | ---: | ---: |
| DS-CNN keyword spotting | 15 | 249,457 | 251,647 | 250,306 |
| EfficientNet-Lite0 | 9 | 25,863,642 | 30,327,896 | 28,644,550 |
| MobileNetV2 | 9 | 20,687,734 | 24,603,652 | 22,962,140 |
| ResNet8 | 9 | 703,575 | 706,123 | 705,230 |
| Visual Wake Words | 9 | 661,543 | 688,201 | 683,885 |
| ped035 detector | 34 | 6,821,993 | 8,827,575 | 8,790,603 |

All six whole-graph means fell below both estimates. In [layer-level BL4 simulation](evaluation/npu/v2/reports/v2_slim_dv_groups.csv), 100 of 175 classification groups still exceeded the Deep estimates. The whole-graph results cannot establish full U55 operator coverage or latency parity.

[Compact build](docs/npu/v2/compact_zh.md) · [Cycle data](evaluation/npu/v2/reports/v2_slim_summary.csv) · [Operator coverage](docs/npu/v2/coverage_zh.md) · [ISA comparison and design goals](npu/md/README.md) · [Historical v1 measurements](evaluation/npu/reports/npu_p7_summary.csv)

## Verification

To audit the **checked-in records** without a board or `work/`, run the command below. It checks 5 P0, 18 P1 and 70 P2 captures, including 13 expected error responses. P2 covers 33 full graphs and 37 targeted cases. The audit checks saved UART counters, simulation signatures, output hashes and instruction profiles. For a fresh hardware run, follow [the FPGA steps](#run-the-tinynpu-board-suite).

```bash
python3 -B -m dv.npu.v2.optimization_gate
```

| Command | What it checks |
| --- | --- |
| [`bash dv/npu/v2/run.sh v2_quickstart`](dv/npu/v2/run.sh) | Prepared v2 command streams against the C model and BL4 SDRAM simulation |
| [`bash dv/npu/v2/uart/uart_boot.sh`](dv/npu/v2/uart/uart_boot.sh) | Ibex, UART boot, bad frames, SRAM execution and unmapped XIP accesses. Also requires Tcl and the RISC-V toolchain |
| [`bash dv/npu/v2/ibex_rf.sh`](dv/npu/v2/ibex_rf.sh) | FPGA register file, read ports, writes and asynchronous reset |
| [`bash dv/run_regression.sh`](dv/run_regression.sh) | [CI](.github/workflows/regression.yml) base SoC tests for bus protocols, peripherals, memory and firmware |
| [`bash dv/run_xip.sh`](dv/run_xip.sh) · [`bash dv/run_sdram.sh`](dv/run_sdram.sh) | Separate Flash-capable and SDRAM configurations |
| [`bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) · [`bash dv/run_p7.sh`](dv/run_p7.sh) | v1 fixed-descriptor C/RTL regression and compiler tests |

The Ibex debug module is disconnected. A software timeout leaves active DMA running. Wait for idle before reusing shared buffers.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`rtl/`](rtl/) · [`rtl/npu/v2/`](rtl/npu/v2/) | SoC, board wrapper, memory controller, v2 frontend, compute engine and APB top |
| [`tools/tinynpu/v2/`](tools/tinynpu/v2/) | ESP-DL frontend, quantization helpers, command codec, code generation and C11 model |
| [`sdk/`](sdk/) · [`sdk/npu/v2/`](sdk/npu/v2/) | Boot firmware, FreeRTOS, board utilities and v2 submission driver |
| [`dv/npu/v2/`](dv/npu/v2/) · [`evaluation/npu/v2/`](evaluation/npu/v2/) | Simulation, board regression, comparisons and archived evidence |
| [`fpga/`](fpga/) | Gowin build scripts, pin and timing constraints, SDRAM source preparation |
| [`rtl/npu/v1/`](rtl/npu/v1/) · [`tools/tinynpu/v1/`](tools/tinynpu/v1/) | v1 hardware and compiler, including shared geometry, ABI and ONNX code used by v2 |
| [`third_party/`](third_party/) | Vendored Ibex and FreeRTOS sources and licenses |

## Documentation

- **TinyNPU v2** · [Index](docs/npu/v2/README.md) · [Command stream and extensions](docs/npu/v2/isa_zh.md) · [Quantization](docs/npu/v2/quant_exact_zh.md) · [Compiler](docs/npu/v2/codegen_zh.md) · [ESP-DL guide](tools/tinynpu/v2/espdl/README.md)
- **SoC and SDK** · [SDK guide](sdk/README.md) · [Memory map](docs/memory_map.md) · [Bridge simulation](docs/ahb_bridge_simulation.md) · [Earlier SoC and XIP manual](docs/architecture_zh.md) · [PDF](docs/architecture_zh.pdf) · [Offline HTML](docs/architecture_zh.html)
- **TinyNPU v1** · [Index](docs/npu/v1/npu_index_zh.md) · [64-byte descriptors](docs/npu/v1/npu_isa_zh.md) · [C model](docs/npu/v1/npu_c_model_zh.md) · [ONNX compiler](tools/tinynpu/v1/README.md) · [Hybrid CPU/NPU runtime](docs/npu/v1/npu_hybrid_zh.md) · [P0–P7 history](docs/npu/v1/npu_history_zh.md)

## License

This project builds on the [Tang Nano 20K Ibex SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139) by Alphonsus Aditya Putera Wahyudi.

Copyright 2026 Alphonsus Aditya Putera Wahyudi.

The original project code is licensed under [Apache 2.0](LICENSE). The vendored [lowRISC Ibex](third_party/ibex/VENDORED.md) sources retain their [Apache 2.0 license](third_party/ibex/LICENSE). The FreeRTOS kernel retains its [MIT license](third_party/FreeRTOS-Kernel/LICENSE.md).
