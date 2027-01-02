# TinyNPU v2 and ESP-DL model benchmarks

[Project overview](../../../README.md) · [All model files](espdl_ab_all_zh.md) · [Full graphs](espdl_ab_compare_zh.md) · [Interactive results](espdl_ab_compare.html) · [Reproduce the measurements](#reproduction)

The A+B evaluation recompiled all 55 files from the pinned ESP-DL model tree. **33 run entirely on the NPU** and **19 use a host CPU and NPU segments**. A+B moved 412 more graph nodes to the NPU across the 19 assisted exports. All 19 still need host operations. Three streaming DOAnet exports are deferred.

**[YOLO26n on A+B](espdl_native_zh.md)** supports the P4 and S3 exports at 512 and 640 with host assistance. The `native` schedule maps all 102 convolutions and four matrix products per graph to NPU instructions. The separate `native-uart` schedule limits repeated transfers on the board. The [same A+B bitstream](../../../evaluation/npu/v2/reports/v2_ab_resources.csv) ran all the full graphs and the NPU segments in this report.

## What the board ran

[Execution and host operations](../../../evaluation/npu/v2/reports/v2_ab_all_models.csv) · [All 85 ESP settings](../../../evaluation/npu/v2/reports/v2_ab_all_compare.csv)

For the 19 assisted files, the C model verified 3,040 of 5,807 nodes on the NPU with the `native` schedule, up from 2,628 with P2 `compute`. This covers all explicit convolution and matrix-product MACs. The host still performs 2,767 nodes as well as packing some operands. The board runs the smaller `native-uart` schedule. Its counters measure the NPU segments alone. Only complete NPU graphs receive a latency ratio against ESP.

[33 FPGA measurements](../../../evaluation/npu/v2/reports/v2_ab_pure_models.csv) · [35 P4 and S31 reference settings](../../../evaluation/npu/v2/reports/v2_ab_pure_compare.csv)

The [converter](../../../tools/tinynpu/v2/espdl/README.md) reads quantized `.espdl` and `.dl` files directly. In the [pinned ESP-DL model tree](https://github.com/espressif/esp-dl/tree/11edaa0007937e5a5173cc5d16f1caf828111c52/models), **17 P4 exports and 16 S3 exports** ran entirely on the A+B NPU. Each file ran once with one sample. All 1,215,560 output bytes matched across the C model, BL4 RTL simulation and FPGA. The largest per-file cycle difference between simulation and hardware was **0.04818%**.

## Latency by model

All times are in milliseconds. **54 MHz is measured on the FPGA.** The 320 MHz projection holds the measured cycle counts constant, including memory stalls. It assumes no additional bandwidth penalty. Only the 54 MHz build was timed on hardware. ESP32-P4 and ESP32-S31 both use the P4 file. The S3 columns refer to a separate export. Each ESP entry shows published `model(ms)` and the ratio of TinyNPU time at 54 MHz to ESP time. Bold indicates a ratio below 1. ImageNet lists multi-core first and single-core second. A dash indicates missing data.

| Model | P4 file at 54 MHz | P4 file at 320 MHz (est.) | ESP32-P4 (ratio) | ESP32-S31 (ratio) | S3 file at 54 MHz | ESP32-S3 (ratio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 0.5 · gesture | 56.056 | 9.459 | 23.8 (2.355×) | 43 (1.304×) | 55.585 | **69.2 (0.803×)** |
| MobileNetV2 · ImageNet | 387.124 | 65.327 | 125.1 (3.095×)<br>164.6 (2.352×) | 302.1 (1.281×)<br>292.2 (1.325×) | 389.316 | **389.7 (0.999×)**<br>**437.9 (0.889×)** |
| YOLO11n 320 · COCO | 1360.522 | 229.588 | 312.5 (4.354×) | 529.9 (2.568×) | 1360.524 | 961.5 (1.415×) |
| Pico · pedestrian | 125.085 | 21.108 | 45.9 (2.725×) | 75.8 (1.650×) | 125.080 | 113.3 (1.104×) |
| OSNet · person ReID | 178.892 | 30.188 | 36.9 (4.848×) | 63.6 (2.813×) | 178.892 | 102.5 (1.745×) |
| PP-OCRv6 · recognition | 234.759 | 39.616 | 77.6 (3.025×) | — | — | — |
| MSR · face proposals | 27.765 | 4.685 | 12.4 (2.239×) | 19 (1.461×) | 27.767 | **32.5 (0.854×)** |
| MNP · face refinement | 6.902 | 1.165 | 2.3 (3.001×) | 3.5 (1.972×) | 6.902 | 5.9 (1.170×) |
| MBF · face features | 573.674 | 96.807 | 146.2 (3.924×) | 277.1 (2.070×) | 573.667 | 464.7 (1.234×) |
| MFN · face features | 341.916 | 57.698 | 81.5 (4.195×) | 155 (2.206×) | 341.893 | 252.1 (1.356×) |
| ESPDet 224 · cat | 147.292 | 24.856 | 45.4 (3.244×) | 79.4 (1.855×) | 145.894 | 120.3 (1.213×) |
| ESPDet 416 · cat | 573.626 | 96.799 | 174.1 (3.295×) | 277 (2.071×) | 567.645 | 418.4 (1.357×) |
| ESPDet 224 · dog | 147.346 | 24.865 | 45.4 (3.246×) | 79.8 (1.846×) | 148.777 | 121 (1.230×) |
| ESPDet 416 · dog | 573.627 | 96.800 | 177.2 (3.237×) | 280.7 (2.044×) | 616.005 | 422.7 (1.457×) |
| ESPDet 224 · face | 166.777 | 28.144 | 47.2 (3.533×) | 85 (1.962×) | 166.766 | 129.4 (1.289×) |
| ESPDet 416 · face | 610.577 | 103.035 | 176.9 (3.452×) | 281.2 (2.171×) | 613.012 | 422.1 (1.452×) |
| ESPDet 224 · hand | 143.335 | 24.188 | 45.3 (3.164×) | 79.2 (1.810×) | 143.329 | 120.1 (1.193×) |

TinyNPU time is the FPGA cycle counter divided by 54,000 cycles/ms. It covers command fetch and execution. It excludes host preprocessing, UART transfer, readback, box decoding and NMS. MSR generates face proposals and MNP runs once per candidate. The OCR measurement covers one cropped text line.

## What the measurements show

The 33 full-graph FPGA runs match **52 of 85 published settings**. The summary counts each model once per chip using its fastest published mode. This selects multi-core for ImageNet on P4 and S3, and single-core on S31. Ratios below 1 favor TinyNPU.

| ESP target | ESP CPU | Models | Median at 54 MHz | TinyNPU faster | Median at 320 MHz (est.) | TinyNPU faster (est.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESP32-P4 | 400 MHz | 17 | 3.244× | 0 | 0.547× | 17 |
| ESP32-S31 | 320 MHz | 16 | 1.967× | 0 | 0.332× | 16 |
| ESP32-S3 | 240 MHz | 16 | 1.232× | 3 | 0.208× | 16 |

- **A+B versus P2.** Total FPGA cycles on the same 33 inputs changed from 590,752,183 to 600,281,724 (+1.61%). Output hashes matched. The P4 OSNet file used 5.47% more cycles. The two average-pooling instructions account for almost the entire increase in the [RTL comparison](espdl_ab_compare_zh.md).
- **YOLO11n 320 at P2.** In the P4 [RTL instruction profile](../../../evaluation/npu/v2/reports/v2_opt_dv_profile.csv), dense 3×3 convolutions account for 40.33% of cycles, concatenation and slicing for 19.24%, and standalone LUTs for 17.39%. The four dynamic PW launches and two row-wise Softmax launches together account for 0.72%. Matrix rearrangement is counted under the operations that perform it.
- **Progress on the same inputs.** Across the 31 files supported before [P0](espdl_p0_zh.md), [P1](espdl_p1_zh.md) and [P2](espdl_p2_zh.md), total FPGA cycles fell from 578,215,835 to 445,635,954 (**22.93%**). Output hashes stayed identical. The two new YOLO11n exports are excluded from this comparison.

**Numerical scope.** The C model, RTL and FPGA implement TinyNPU rounding. Against a separate NumPy model of ESP rounding, all 16 S3 samples matched exactly. All 17 P4 samples had some differing codes. P4 rounds ties to even where some TinyNPU operations round them away from zero. For example, P4 YOLO11n 320 differed at 163,430 of 302,400 codes, with a highest-score box IoU of 0.922436. Both ImageNet samples preserved the top class and OCR preserved the decoded text. These sample checks do not establish accuracy or mAP on a dataset. The ESP times come from published results on different hardware and memory systems.

**Host-assisted execution.** Eight larger YOLO11 graphs, four YOLO26 graphs, three OCR graphs, two TDNNs and two LT-DETRv2 graphs can run with `espdl --staged native`. The [A+B scan](../../../evaluation/npu/v2/reports/v2_ab_scan.csv) records the first compiler rejection and remaining host operations. The [per-node schedule](../../../evaluation/npu/v2/reports/v2_ab_native_nodes.csv) lists the selected execution path for every assisted node.

[P2 FPGA cycles and logs](espdl_p2_board_zh.md) · [55 conversion results](../../../evaluation/npu/v2/reports/v2_opt_results.csv) · [52 P2 settings and original sources](../../../evaluation/npu/v2/reports/v2_opt_compare.csv) · [Sample outputs](../../../evaluation/npu/v2/reports/v2_opt_semantics.csv) · [Published metrics and methodology](espdl_public_zh.md)

## 32 and 64 MAC at the same clock

The separate [64 MAC experiment](../../../evaluation/npu/v2/mac64/README.md) replays the 17 P4 exports with two isolated RTL variants. Expanding the array and doubling activation SRAM from 16 to 32 KiB reduced total simulated cycles from 300.62 M to 256.72 M, or **17.1% higher throughput** at equal frequency. The FPGA build still uses 32 MAC. Both variants passed C and RTL checks. FPGA validation and ASIC timing remain open.

Download and open the standalone HTML files locally to explore [clock scaling from board cycles](../../../evaluation/npu/v2/tinynpu-v2-frequency.html) or [MAC and SRAM scaling from RTL cycles](../../../evaluation/npu/v2/mac64/index.html). The 320 MHz setting is a projection.

## Reproduction

Run the commands in the [project root](../../../README.md#quick-start) on Linux or WSL with Python 3.10–3.12, a C11 compiler named `cc`, GNU Make, G++ and Verilator 5. For an existing Python environment, install the pinned dependencies and skip the virtual environment setup.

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

The [converter](../../../tools/tinynpu/v2/espdl/README.md) preserves quantized weights and exponents, repacks tensors, emits the stream and checks a sample with the C model. The package includes `model.cmd`, parameters, `manifest.json`, a board `plan.json` and reference outputs. This example produces **23 launches in 185 words**. The simulation checks 120,596 tensor bytes in 372,602 cycles. The separate ESP rounding check reports 15 differing codes out of 16 for this P4 sample. The [MobileNetV2 walkthrough](mobilenetv2_zh.md) shows the same verification workflow on an ImageNet classifier.

For your own unencrypted EDL1/EDL2 file, use `--input sample.npy --target p4` or `--input sample.npy --target s3` with a quantized INT8 sample in the model's logical layout. See [v2 code generation](codegen_zh.md) and the [P2 input preparation steps](espdl_p2_zh.md#复现与审计).

### Check the saved measurements

The following commands check the archived counters, UART logs, simulation signatures, instruction profiles, outputs and interactive chart. They need the Python dependencies above. The audit covers the A+B runs as well as 5 P0, 18 P1 and 70 P2 captures, including 13 expected error responses. Add `--local` to the first two commands only if the local model packages and board captures are present.

```bash
python3 -B -m evaluation.npu.v2.espdl.pure --check
python3 -B -m evaluation.npu.v2.espdl.ab_coverage --check
python3 -B -m evaluation.npu.v2.espdl_ab_chart --check
```

To run new measurements, follow the [full-graph procedure](espdl_ab_compare_zh.md#复核) and [host-assisted procedure](espdl_ab_all_zh.md#复核). The two use different schedules. Preserve the suite order and process count for comparable RTL cycle counts. The [board setup](../../../README.md#run-the-tinynpu-board-suite) describes the bitstream, firmware and UART connection.
