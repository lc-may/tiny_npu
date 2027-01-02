# TinyNPU v2 on Tang Nano 20K

[![Base SoC regression](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml/badge.svg?branch=main)](https://github.com/lc-may/tiny_npu/actions/workflows/regression.yml?query=branch%3Amain)

TinyNPU v2 is a programmable integer inference accelerator for the Sipeed Tang Nano 20K. The repository includes the SystemVerilog SoC, a Python compiler, a C11 functional model and the RISC-V firmware. You can [compile a five-class CNN and check every layer against RTL](#quick-start) on a Linux PC before connecting a board.

The current **A+B** FPGA build pairs a **54 MHz NPU** with a **27 MHz Ibex RV32IMC**. It has 32 INT8 MAC lanes, two signed INT16 dot-product lanes and **31,356 B** of NPU storage including registers. The CPU and accelerator share 8 MiB of SDRAM.

[Models](#supported-models) · [Operators](#supported-operators) · [U55-32 comparison](#tinynpu-vs-arm-ethos-u55-32) · [Quick start](#quick-start) · [Compiler](#compile-your-own-model) · [Firmware API](#firmware-api) · [FPGA](#fpga-implementation) · [Architecture](#architecture) · [Documentation](#documentation)

中文资料 · [v2 文档](docs/npu/v2/README.md) · [RTL 架构](docs/npu/v2/architecture_zh.md) · [指令集](docs/npu/v2/isa_zh.md) · [C 模型原理](docs/npu/v2/c_model_zh.md) · [逐步运行 MobileNetV2](docs/npu/v2/mobilenetv2_zh.md)

## Supported models

Choose the **exact variant and input shape** when checking support. For example, YOLO11n detection at 320 × 320 fits in one NPU submission. The 640 × 640 graph needs host assistance. Sizes below describe the model input before packing, in height × width order.

### Full graphs on the current FPGA

The NPU runs every operator in these graphs. The CPU loads the model and submits the command stream. Image preparation, box decoding, NMS where applicable, and text decoding run outside the graph. The [board records](docs/npu/v2/verification_zh.md) cover fixed samples checked with the C model and RTL simulation.

| Task | Verified model | Input | Graph output or scope |
| --- | --- | --- | --- |
| Image classification | MobileNetV2 | 224 × 224 RGB | 1,000 ImageNet scores · [C walkthrough](docs/npu/v2/mobilenetv2_zh.md) |
| Gesture recognition | MobileNetV2 0.5 | 128 × 128 RGB | Gesture classification |
| Object detection | YOLO11n COCO | 320 × 320 RGB | Six raw detection heads. The NPU also computes the attention block |
| Object detection | ESPDet Pico | 224 × 224 and 416 × 416 for cat, dog and face · 224 × 224 for hand | Separate task-specific detectors |
| Pedestrian detection | Pico | 224 × 224 RGB | Raw detection heads |
| Face detection | MSR and MNP | 120 × 160 and 48 × 48 RGB | MSR proposes faces. MNP refines one candidate per invocation |
| Face recognition | MBF and MFN | 112 × 112 RGB | Face embeddings |
| Person re-identification | OSNet | 192 × 96 RGB | Person embeddings |
| Text recognition | PP-OCRv6 recognition, INT8 | 48 × 320 RGB | One cropped text line |

### Models with host assistance

A Python process on the **host PC** executes the remaining graph and prepares NPU inputs. Ibex submits the packaged segments. The [board schedule](docs/npu/v2/espdl_staged_zh.md) bounds UART transfers and may offload fewer operations than the compute-focused C run.

| Model | Tested input | Division of work |
| --- | --- | --- |
| YOLO11n detection, pose (v1 and v2), segmentation | 640 × 640 | The host coordinates tiles, layout changes and unsupported head operations |
| YOLO26n detection | 512 × 512 and 640 × 640 | The compute-focused path maps 102 convolutions and four matrix products per graph. Host packing and wide lookups remain |
| LT-DETRv2-S | 512 × 512 and 640 × 640 | Stage the weights and run supported projections and convolutions in segments |
| PP-OCRv6 detection and INT16 recognition | 736 × 736 detection · 48 × 320 and 48 × 640 recognition | The host handles unsupported layout and wide-precision operations |
| SV-TDNN-Tiny speaker verification | 300 × 80 or 600 × 80 features | The NPU handles selected convolutions and projections. The host computes statistics pooling, square roots and division |

See the [per-node mapping](evaluation/npu/v2/reports/v2_ab_native_nodes.csv) and [board packet map](evaluation/npu/v2/reports/v2_ab_uart_map.csv) for exact placement. Floating-point streaming DOAnet remains unsupported.

### Earlier v2 board suites

The [compact FPGA suite](docs/npu/v2/compact_zh.md) also ran the following models. Their archived timings belong to the `slim02` build. The current A+B image has different routing and extensions.

| Workload | Model input | Verified variant |
| --- | --- | --- |
| Keyword spotting (KWS) | 49 × 10 × 1 MFCC features | DS-CNN, 12 classes. Feature extraction runs outside the graph |
| Visual Wake Words (VWW) | 96 × 96 RGB | Two classes, original and separately tested channel-pruned graphs |
| Image classification | 32 × 32 RGB | ResNet8, 10 classes |
| ImageNet | 224 × 224 RGB | MobileNetV2 1.0 with 1,001 outputs and EfficientNet-Lite0 with 1,000 outputs |
| Pedestrian detection | 224 × 224 RGB | `ped035`, a MobileNetV2-0.35 backbone and three YOLOv5-style detection heads |

These [classification packages](docs/npu/v1/npu_u55_models_zh.md) use model-specific conversion paths. The v2 CLI accepts static FP32 ONNX, supported quantized model files and pure-NPU v1 packages. It has no general TFLite importer.

## Supported operators

The [ISA](docs/npu/v2/isa_zh.md) defines **22 base opcodes**. The compiler can fuse operations, select an extended mode or build a sequence of launches. The [ONNX frontend](tools/tinynpu/v1/README.md) and the [explicit graph APIs](tools/tinynpu/v2/graph/) expose different subsets.

| Family | Base opcodes | Common operations and constraints |
| --- | --- | --- |
| Convolution and linear | `CONV3`, `PW`, `DENSE3`, `DW`, `DW5`, `FC` | RGB 3×3 stem, 1×1 pointwise, dense spatial convolution, depthwise 3×3 and 5×5, fully connected on a 1×1 vector |
| Arithmetic | `ADD`, `MUL`, `EW` | Add, subtract, multiply, minimum and maximum. EW can broadcast the right input over H, W and C |
| Activation and normalization | `RELU6`, `SILU`, `LUT`, `SOFTMAX` | Programmable INT8 clipping including ReLU and ReLU6, Q4.4 SiLU, byte-indexed tables and vector Softmax |
| Pooling and reduction | `MAX5`, `MAXPOOL`, `AVGPOOL`, `GAP` | 5×5 max, local max and average up to 5×5, global average and scaled spatial reductions |
| Tensor layout | `CONCAT`, `SLICE`, `IM2COL3` | Channel concatenation and aligned contiguous slicing, 3×3 patch extraction |
| Resize | `UP2`, `BILINEAR2` | Nearest-neighbor and asymmetric bilinear upsampling by 2 on both axes |

**Extended modes.** Explicit windows support strides and dilations of 1 or 2 per axis. Dense kernels reach 16 × 16 with `Kh × Kw × Cin ≤ 2,044`. Depthwise kernels reach 8 × 8 with depth multiplier 1, subject to row-buffer limits. Other modes include per-channel PReLU via 1×1 DW, runtime PW weights up to 64 KiB, row Softmax, strided 2D word copies and paired INT16 dot products with separate 48-bit accumulators. [YOLO11n attention](tools/tinynpu/v2/espdl/attention.py) combines matrix products, row Softmax and layout operations.

**Compiler mappings.** Eligible batch normalization folds into convolution weights. A convolution can incorporate residual addition, clipping and activation. Fixed INT8 domains allow tables for sigmoid, tanh, hard-swish, leaky ReLU and GELU. Reshape and squeeze can disappear when physical indexing is unchanged. Channel splits, transposed convolution, reductions, ArgMax and static LSTM have [restricted mappings](docs/npu/v2/coverage_zh.md). The coverage study maps 55 Vela operator names to specific shapes and data types. Some require explicit graph APIs.

**Quantization.** The [integer arithmetic guide](docs/npu/v2/quant_exact_zh.md) explains per-channel rescaling, Q31 multiplication and Q16 residual addition. For selected projections with 8-bit weights and 16-bit activations, the tools can generate a [bounded INT8 decomposition](tools/tinynpu/v2/graph/w8a16.py) or use the [two INT16 lanes on A+B](tools/tinynpu/v2/espdl/native.py).

**Shape and memory limits.** Most activations use NHWC with channels padded to multiples of four. A single launch is limited to 224 × 224 spatial geometry and up to 1,280 channels, with tighter limits for some operators. A full tensor slot holds 1,310,720 B. For a compatible stride-2 RGB stem, the [packer](tools/tinynpu/v2/espdl/compiler.py) can group 2 × 2 pixels into 12 channels, so a 416 × 416 image enters the NPU as 208 × 208 × 12. Other large shapes may require tiling or a host schedule.

## TinyNPU vs. Arm Ethos-U55-32

The clearest cycle savings in the archived suite are on **ped035, MobileNetV2 and EfficientNet-Lite0**. The smaller KWS and ResNet8 graphs were within 1% of both U55 estimates.

The table compares **measured TinyNPU FPGA cycles** on the 54 MHz `slim02` build with **Arm Vela 5.3.0 estimates** for the same source graphs under two Ethos-U55-32 system configurations. Each saving is `100 × (Vela cycles − TinyNPU mean cycles) / Vela cycles`. Means are displayed to the nearest cycle.

| Model | FPGA runs | TinyNPU mean | Vela Deep | Saving vs. Deep | Vela High End | Saving vs. High End |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DS-CNN KWS | 15 | 249,457 | 251,647 | 0.87% | 250,306 | 0.34% |
| ResNet8 | 9 | 703,575 | 706,123 | 0.36% | 705,230 | 0.23% |
| VWW | 9 | 661,543 | 688,201 | 3.87% | 683,885 | 3.27% |
| MobileNetV2 | 9 | 20,687,734 | 24,603,652 | **15.92%** | 22,962,140 | **9.91%** |
| EfficientNet-Lite0 | 9 | 25,863,642 | 30,327,896 | **14.72%** | 28,644,550 | **9.71%** |
| ped035 | 34 | 6,821,993 | 8,827,575 | **22.72%** | 8,790,603 | **22.39%** |

[FPGA runs and cycle counts](evaluation/npu/v2/reports/v2_slim_summary.csv) · [Vela classification estimates](evaluation/npu/reports/npu_u55_32_efficiency.csv) · [Detector estimates](evaluation/npu/v2/reports/v2_yolo_all_vela.csv) · [ISA design decisions](npu/md/README.md#isa)

The following design choices affect how much work the software schedules.

- **Fewer software-visible starts on selected graphs.** The [Vela probes](evaluation/npu/reports/npu_isa_u55_32.csv) for a 16 × 16 × 16 to 16 × 16 × 32 pointwise convolution with residual addition and 10-class Softmax used 3 and 27 compute starts respectively. TinyNPU can express each of those cases with one `LAUNCH`. Setup words and internal DMA still cost cycles. Start counts alone cannot predict latency.
- **Explicit control of data movement.** A TinyNPU launch describes a complete supported operator. Hardware sequences the tiles, loads OC4 weights, overlaps eligible transfers and writes back the result. The open [C model](docs/npu/v2/c_model_zh.md) lets you check intermediate tensors and DMA counts against [RTL](dv/npu/v2/tb_stream.cpp) at each launch.

The comparison covers accelerator cycles. U55 silicon latency, power and area were not measured. Different lowering and memory assumptions affect the results. In [layer-level simulation](evaluation/npu/v2/reports/v2_slim_dv_groups.csv), 100 of 175 classification groups took more cycles than Deep predicted. A whole-graph advantage does not imply that every layer runs faster.

## Quick start

This example builds a residual CNN from scratch, quantizes it and checks three inputs on the v2 C model and RTL. It needs no pretrained weights or FPGA. Run the Bash commands from the same Linux or WSL shell.

### 1. Set up the tools

Install Git, Python 3.10–3.12 with `venv`, a C11 compiler available as `cc`, G++, GNU Make and Verilator 5. Python 3.12 was used for the example. The compiler uses the shared [ONNX dependencies](tools/tinynpu/v1/requirements.txt). The optional image converter adds Pillow.

```bash
git clone https://github.com/lc-may/tiny_npu.git
cd tiny_npu
python3 -m venv work/venv
source work/venv/bin/activate
python -m pip install -r tools/tinynpu/v1/requirements.txt -r tools/tinynpu/v2/espdl/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -B -m tools.tinynpu.v2.isa.selftest
```

The ISA check runs eight tests. Each build needs a fresh `--out` directory. The simulation runner expects its suite at `work/p1/<suite>`. If `work/p1/v2_readme_onnx` already exists, reuse it from step 3 or choose a new suite name throughout the examples.

### 2. Compile an ONNX classifier

The [fixture generator](tools/tinynpu/v1/selftest.py) creates an FP32 ONNX model, 32 calibration inputs, three validation inputs and a v1 package. The **v2 compiler** reads the ONNX file and produces a new package.

```bash
demo=$(mktemp -d)
python -B -m tools.tinynpu.v1.selftest --out "$demo/fixture"
python -B -m tools.tinynpu.v2 compile "$demo/fixture/classifier.onnx" \
  --calibration "$demo/fixture/calibration.npy" \
  --validation "$demo/fixture/validation.npy" \
  --samples 3 --out work/p1/v2_readme_onnx
python -B -m tools.tinynpu.v2 inspect work/p1/v2_readme_onnx
python -B -m tools.tinynpu.v2.isa disasm work/p1/v2_readme_onnx/model.cmd
```

Expect `6 launches, 69 words (276 bytes), 3 samples` and `Board plan: plan.json`. The six launches are `CONV3 → DW + residual ADD → MAXPOOL → GAP → FC → SOFTMAX`. In the disassembly, `SET24` and `SET32` update fields that persist across launches. The number of words includes the final `END`.

### 3. Check the C model and simulate the RTL

```bash
bash dv/npu/v2/run.sh v2_readme_onnx
```

The ONNX package carries reference outputs generated by the shared v1 frontend. `inspect` checks package integrity. The [simulation runner](dv/npu/v2/run.sh) builds the v2 C model and Verilator testbench, compares the output at each launch and checks the final SDRAM image, status, index and DMA counters. Look for **three `PASS C+DV` lines**, each with `words=69 launches=6 bytes=596`. The `bytes` field counts all intermediate outputs checked for one sample.

For a software-only integration, allocate an 8 MiB SDRAM image on a little-endian host and load the files at the offsets in `plan.json`. Call [`tn2_model_run`](tools/tinynpu/v2/cmodel/tn2_model.h) with the command address, word count and an optional per-launch callback. The [C model guide](docs/npu/v2/c_model_zh.md) covers callback lifetime and error codes. The C model reports DMA words. Cycle measurements come from RTL simulation or the board.

### 4. Read a classification result

The first sample has five classes stored in eight physical bytes. The example reads the reference file that the preceding run verified. Decode only the logical classes and use this head's scale and zero point.

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

p = Path("work/p1/v2_readme_onnx")
m = json.loads((p / "manifest.json").read_text())
head = m["outputs"][0]
raw = np.fromfile(p / (m["samples"][0] + ".gold"), dtype=np.int8)
q = raw[:head["shape"][-1]]
scores = (q.astype(np.float32) - head["zero"]) * head["scale"]
print(q.tolist(), int(scores.argmax()), float(scores.max()))
PY
```

Expected output is `[-84, -87, -71, -68, -75] 3 0.234375`. Class indices start at zero. For a full-size classifier, follow the [MobileNetV2 tutorial](docs/npu/v2/mobilenetv2_zh.md) to run the [standalone C example](tools/tinynpu/v2/cmodel/examples/mbv2_trace.c) and compare its [62 output snapshots](evaluation/npu/v2/reports/v2_mbv2_trace.csv).

## Compile your own model

### Static FP32 ONNX

Use a single input, batch 1, fixed dimensions and layout `[1,C,H,W]` or `[1,C]`. Save representative preprocessed samples as float32 NumPy arrays with shape `[N,C,H,W]` or `[N,C]`. Match deployment channel order, normalization and cropping. Use a separate validation set when measuring quantization error.

```bash
python -B -m tools.tinynpu.v2 compile net.onnx \
  --calibration calibration.npy --validation validation.npy \
  --samples 3 --out work/p1/v2_my_net
python -B -m tools.tinynpu.v2 inspect work/p1/v2_my_net
python -B -m tools.tinynpu.v2.isa disasm work/p1/v2_my_net/model.cmd
bash dv/npu/v2/run.sh v2_my_net
```

1. **Calibrate and optimize.** The frontend evaluates the FP32 graph, rewrites supported patterns, selects INT8 scales, packs weights and allocates SDRAM. The v2 encoder emits a stream of field updates and launches. Use `--no-fuse-residual` to isolate a residual branch or `--max-weight-expansion` to bound convolution rewrites.
2. **Check accuracy.** `--samples` selects how many inputs to package and evaluate. With no validation set the compiler uses calibration samples. For a single classification head, `--labels labels.npy` accepts a one-dimensional integer array covering the evaluation set. `--max-error` can reject a package when a final output exceeds the specified absolute error after dequantization.
3. **Check deployment.** Look for `plan.json` in the `inspect` output before running the last command. A missing plan means the package cannot be loaded by the board runner as generated. Check the [input layout, memory limits and package rules](docs/npu/v2/codegen_zh.md). An unsupported ONNX graph does not automatically fall back to the CPU.

### Other input formats

- **Pure-NPU v1 package.** Re-encode an existing package with `python -B -m tools.tinynpu.v2 convert path/to/package --out work/p1/v2_import`. The tool retains the parameters and reference samples. In the quick start, converting `"$demo/fixture/package"` produces the same `model.cmd` as direct ONNX compilation.
- **Quantized `.espdl` or `.dl` file.** Use `python -B -m tools.tinynpu.v2 espdl model.espdl --input sample.npy --out work/p1/v2_imported`. Provide quantized input in the model's logical layout. Use `--example-root` instead for supported example images. The [converter guide](tools/tinynpu/v2/espdl/README.md) covers target selection, input packing and host inference.
- **Host-assisted graph.** For the quantized-file importer, `--staged native` prioritizes offload and `--staged native-uart` limits board transfers. Both first try the full graph. A staged plan replays the NPU segments for the packaged sample. For a new input, rerun [host inference](tools/tinynpu/v2/espdl/staged.py) to regenerate intermediate inputs.

### What to inspect in a package

| File | What to check |
| --- | --- |
| `manifest.json` | ABI, logical shapes, physical sizes, output heads, sample names and file hashes |
| `model.cmd`, `model.params`, `model.params2` | Little-endian stream and constant banks. The second bank may be empty |
| `calibration.json`, `quantization.json`, `v1_accuracy.json` | ONNX ranges, quantization choices and FP32 versus INT8 errors |
| `plan.json` | Upload file names, byte offsets, CRCs, per-case word counts and absolute output addresses |
| `*.gold`, `*.reference.tensors` | Expected final outputs and intermediate tensors. Copy a tensor during its callback before the next launch reuses the buffer |

## Firmware API

Include [`tn2_submit.h`](sdk/npu/v2/tn2_submit.h) and link [`tn2_submit.c`](sdk/npu/v2/tn2_submit.c) with the shared [polling driver](sdk/bsp/tiny_npu.c). Use `sdk/include` and `sdk/npu/v2` as include directories. Load parameters, input and command bytes at `0x30000000 + offset` from the plan. Supply the **byte address** and **word count** to the v2 driver.

```c
#include "tn2_submit.h"

int run_case(uint32_t cmd_offset, uint32_t words, uint32_t timeout_ticks,
             tn_report *report) {
    int rc = tn2_submit(0x30000000u + cmd_offset, words);
    if (rc != TN_OK) return rc;
    return tn_wait(timeout_ticks, report);
}
```

For `sample_0000` above, `cmd.offset = 0x750000` and `words = 69`. This submits `TN_LIST = 0x30750000`. Passing 276 would request four times the intended command bytes. After `TN_OK`, read the first head at `0x30770000` and use `report->clocks / (double)report->clock_hz` for accelerator seconds.

`tn_poll` supports nonblocking operation. `tn_wait` counts CPU timer ticks. A software timeout leaves DMA active, so wait for idle before reusing the command or tensor buffers. On failure, inspect `report->status` and `report->index` against the [register and error table](docs/npu/v2/isa_zh.md#2-提交与计数).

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

After the [classifier simulation](#quick-start), close other serial and JTAG clients and replace `COM27` with the board port. Run the commands in Windows PowerShell at the repository root. The Windows and WSL paths must refer to the same checkout.

```powershell
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2
.\sdk\fpga-build.ps1 -Npu -NpuVersion 2 -CheckOnly
.\dv\npu\v2\regression.ps1 -Suite v2_readme_onnx -Port COM27 -ResumeAfterDV
```

[The board script](dv/npu/v2/regression.ps1) verifies the simulation signature, loads `fpga/npu_v2/impl/pnr/tangnano20k_npu_v2.fs` into volatile FPGA SRAM over JTAG, transfers the `tn2test` firmware over UART and runs the same package. It replaces the running FPGA configuration and test buffers, leaving Flash unchanged. Omitting `-ResumeAfterDV` runs C/RTL simulation first. A successful run writes [reports](evaluation/npu/v2/reports/) named after the suite, including `v2_readme_onnx.csv`. Use a new suite name when you want to preserve a previous run.

### Routed FPGA resources

| Whole SoC | Logic | Registers | CLS | BSRAM | RAM16 | DSP | Setup | Hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [A+B UART](evaluation/npu/v2/reports/v2_ab_resources.csv) | 20,519 | 6,831 | 10,350 / 10,368 | 30 / 46 | 126 / 128 | 20.75 / 24 | +0.004 ns | +0.227 ns |
| [P2 UART](evaluation/npu/v2/reports/v2_opt_p2_resources.csv) | 19,767 | 6,678 | 10,204 / 10,368 | 30 / 46 | 126 / 128 | 18.75 / 24 | +0.030 ns | +0.256 ns |
| [P2 XIP experiment](evaluation/npu/v2/reports/v2_opt_p2_xip_resources.csv) | 19,680 | 6,721 | 10,192 / 10,368 | 30 / 46 | 126 / 128 | 18.75 / 24 | +0.229 ns | +0.074 ns |

The A+B build has **18 CLS free**. Both clocks met their constraints. Setup margin is small and Gowin warns about general routing for `clk_27m_d` (PR1014). Rerun [timing and resource checks](sdk/fpga-build.ps1) after design changes. These checks cover internal clocks only. A+B reserves the window buffer for bilinear resize. Nearest-neighbor resize and pooling share the scalar path, which increases read traffic for nearest-neighbor and overlapping max pooling.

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
        ENG --> EXT["Row Softmax · 2D moves · 2 INT16 MAC lanes"]
        EXT <--> DMA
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

### TinyNPU

1. [`tn2_submit`](sdk/npu/v2/tn2_submit.c) programs a 64-byte-aligned SDRAM address and a 32-bit word count. Each stream can hold up to 16,384 words and 1,024 launches.
2. [`op_dispatch`](rtl/npu/v2/frontend/op_dispatch.sv) fetches up to 16 words at a time. A `LAUNCH` supplies D0 and uses the current D1–D15. The next launch waits for execution and writeback to complete.
3. The [MAC array](rtl/npu/v2/compute/tn_mac.sv) feeds 16 accumulators from 32 multipliers across four pixels and four output channels. [Requantization](rtl/npu/v2/compute/tn_quant.sv) supports per-channel scaling, Q31 rounding and Q16 residual addition.
4. The [APB top](rtl/npu/v2/top/apb_tiny_npu.sv) shares one DMA channel between commands and data. For a successful run, `clocks = fetch_clocks + exec_clocks + launches`. Execution includes memory stalls. Data word counters exclude instruction fetches.

Use matching firmware, compiler and RTL versions. Older v2 images share ABI `0x544e0200` and can lack newer modes.

### On-chip memory

The [operand cache](rtl/npu/v2/compute/tn_operand_cache.sv) holds **16 KiB of activations and 8 KiB of weights**. A [2 KiB row buffer](rtl/npu/v2/compute/tn_dense_rows.sv) supports dense convolution. Standalone lookup and Softmax operations reuse a weight bank. Fused lookups reuse the row buffer.

The **26 KiB** above describes the three main buffers. The [routed A+B storage bound](evaluation/npu/v2/reports/v2_ab_resources.csv) counts whole memory primitives and all NPU registers, including control and pipeline state.

| NPU resources | Accounting | Upper bound |
| --- | ---: | ---: |
| Block RAM | 13 × 2,304 B | 29,952 B |
| Distributed RAM | 102 × 8 B | 816 B |
| Registers | 4,704 bits | 588 B |
| **Total** | **644 B below 32,000 B** | **31,356 B** |

The CPU ROM, CPU SRAM, Ibex register file and shared SDRAM are outside this NPU budget.

## Verification

Use this small suite to isolate command decoding, malformed streams and error recovery without an external model. The preparation command creates a new directory once. Rerun only the last line for subsequent simulations. Expect **15 C/RTL cases**.

```bash
python -B -m dv.npu.v2.suite prepare boundary v2_quickstart
bash dv/npu/v2/run.sh v2_quickstart
```

| Command | What it checks |
| --- | --- |
| [`bash dv/npu/v2/run.sh v2_quickstart`](dv/npu/v2/run.sh) | Prepared v2 command streams against the C model and BL4 SDRAM simulation |
| [`bash dv/npu/v2/uart/uart_boot.sh`](dv/npu/v2/uart/uart_boot.sh) | Ibex, UART boot, bad frames, SRAM execution and unmapped XIP accesses. Also requires Tcl and the RISC-V toolchain |
| [`bash dv/npu/v2/ibex_rf.sh`](dv/npu/v2/ibex_rf.sh) | FPGA register file, read ports, writes and asynchronous reset |
| [`bash dv/run_regression.sh`](dv/run_regression.sh) | [CI](.github/workflows/regression.yml) base SoC tests for bus protocols, peripherals, memory and firmware |
| [`bash dv/run_xip.sh`](dv/run_xip.sh) · [`bash dv/run_sdram.sh`](dv/run_sdram.sh) | Separate Flash-capable and SDRAM configurations |
| [`bash dv/run_tn_model.sh --rtl`](dv/run_tn_model.sh) · [`bash dv/run_p7.sh`](dv/run_p7.sh) | v1 fixed-descriptor C/RTL regression and compiler tests |

The [three-way verification guide](docs/npu/v2/verification_zh.md) explains when a package passes the C, RTL and board checks. The [model benchmark report](docs/npu/v2/espdl_comparison.md) includes the commands for auditing archived measurements. The Ibex debug module is disconnected in this build.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`rtl/`](rtl/) · [`rtl/npu/v2/`](rtl/npu/v2/) | SoC, board wrapper, memory controller, v2 frontend, compute engine and APB top |
| [`tools/tinynpu/v2/`](tools/tinynpu/v2/) | Model import, quantization helpers, command codec, code generation and C11 model |
| [`sdk/`](sdk/) · [`sdk/npu/v2/`](sdk/npu/v2/) | Boot firmware, FreeRTOS, board utilities and v2 submission driver |
| [`dv/npu/v2/`](dv/npu/v2/) · [`evaluation/npu/v2/`](evaluation/npu/v2/) | Simulation, board regression, comparisons and archived evidence |
| [`fpga/`](fpga/) | Gowin build scripts, pin and timing constraints, SDRAM source preparation |
| [`rtl/npu/v1/`](rtl/npu/v1/) · [`tools/tinynpu/v1/`](tools/tinynpu/v1/) | v1 hardware and compiler, including shared geometry, ABI and ONNX code used by v2 |
| [`third_party/`](third_party/) | Vendored Ibex and FreeRTOS sources and licenses |

## Documentation

- **TinyNPU v2** · [Index](docs/npu/v2/README.md) · [Command stream and extensions](docs/npu/v2/isa_zh.md) · [Quantization](docs/npu/v2/quant_exact_zh.md) · [Compiler](docs/npu/v2/codegen_zh.md) · [Quantized model importer](tools/tinynpu/v2/espdl/README.md)
- **SoC and SDK** · [SDK guide](sdk/README.md) · [Memory map](docs/memory_map.md) · [Bridge simulation](docs/ahb_bridge_simulation.md) · [Earlier SoC and XIP manual](docs/architecture_zh.md) · [PDF](docs/architecture_zh.pdf) · [Offline HTML](docs/architecture_zh.html)
- **TinyNPU v1** · [Index](docs/npu/v1/npu_index_zh.md) · [64-byte descriptors](docs/npu/v1/npu_isa_zh.md) · [C model](docs/npu/v1/npu_c_model_zh.md) · [ONNX compiler](tools/tinynpu/v1/README.md) · [Hybrid CPU/NPU runtime](docs/npu/v1/npu_hybrid_zh.md) · [P0–P7 history](docs/npu/v1/npu_history_zh.md)

## License

This project builds on the [Tang Nano 20K Ibex SoC](https://github.com/Alphonsusadt/tangnano20k-ahb-apb-soc/tree/fd6b957a9511e79ffd7066b3b2262125d176b139) by Alphonsus Aditya Putera Wahyudi.

Copyright 2026 Alphonsus Aditya Putera Wahyudi.

The original project code is licensed under [Apache 2.0](LICENSE). The vendored [lowRISC Ibex](third_party/ibex/VENDORED.md) sources retain their [Apache 2.0 license](third_party/ibex/LICENSE). The FreeRTOS kernel retains its [MIT license](third_party/FreeRTOS-Kernel/LICENSE.md).
