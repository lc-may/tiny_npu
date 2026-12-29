/* Host regression of the same portable hybrid runtime linked into the SDK. */
#include "tiny_npu_hybrid.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint8_t sdram[TN_HYBRID_SDRAM_SIZE];

static uint8_t *at(uint32_t address) {
    return sdram + (address - TN_HYBRID_SDRAM_BASE);
}

static void write_plan(const tn_op_desc *stages, unsigned stage_count,
                       const tn_op_desc *npu, unsigned npu_count, uint32_t flags) {
    tn_hybrid_header header = {0};
    header.magic = TN_HYBRID_MAGIC;
    header.version = TN_HYBRID_VERSION;
    header.stage_count = stage_count;
    header.npu_count = npu_count;
    header.desc_offset = 64u * (stage_count + 1u);
    header.total_bytes = header.desc_offset + 64u * npu_count;
    header.flags = flags;
    assert(header.total_bytes <= TN_YOLO_SCRATCH - TN_LIST);
    memcpy(at(TN_LIST), &header, sizeof header);
    memcpy(at(TN_LIST + 64u), stages, stage_count * sizeof *stages);
    if (npu_count) memcpy(at(TN_LIST + header.desc_offset), npu, npu_count * sizeof *npu);
}

static tn_op_desc cpu_op(unsigned code, uint32_t src, uint32_t dst,
                         unsigned h, unsigned w, unsigned c) {
    tn_op_desc d = {0};
    d.cmd = code;
    d.x = src;
    d.y = dst;
    d.hin = d.hout = (uint16_t)h;
    d.win = d.wout = (uint16_t)w;
    d.cin = d.cout = (uint16_t)c;
    d.zx = d.zy = -5;
    return d;
}

static tn_op_desc npu_stage(unsigned first, unsigned count) {
    tn_op_desc d = {0};
    d.x = first;
    d.rhs = count;
    return d;
}

static tn_op_desc dummy_npu(uint32_t src, uint32_t dst) {
    tn_op_desc d = cpu_op(TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_RELU6, src, dst, 1, 1, 4);
    d.clip_min = -128;
    d.clip_max = 127;
    return d;
}

static void expect(uint32_t address, const int8_t *bytes, size_t size) {
    assert(memcmp(at(address), bytes, size) == 0);
}

static void run_cpu(tn_op_desc stage) {
    tn_hybrid_backend backend = {0};
    tn_hybrid_report report;
    write_plan(&stage, 1, NULL, 0, 0);
    assert(tn_hybrid_validate(sdram) == TN_OK);
    assert(tn_hybrid_execute(sdram, &backend, 100, &report) == TN_OK);
    assert(report.stage_index == 0 && report.stages_completed == 1);
    assert(report.cpu_stages == 1 && report.npu_commands == 0);
    assert(report.cpu_kernel_ticks == 0 && report.total_ticks == 0);
}

static void test_resize(void) {
    const int8_t input[] = {-3, 99, 99, 99, 0, 99, 99, 99};
    const int8_t linear[] = {-3, -5, -5, -5, -1, -5, -5, -5, 0, -5, -5, -5};
    const int8_t nearest_floor[] = {-3, -5, -5, -5, -3, -5, -5, -5, 0, -5, -5, -5};
    const int8_t nearest_ceil[] = {-3, -5, -5, -5, 0, -5, -5, -5, 0, -5, -5, -5};
    memcpy(at(TN_A), input, sizeof input);
    tn_op_desc d = cpu_op(TN_HYBRID_RESIZE_LINEAR, TN_A, TN_B, 1, 2, 1);
    d.wout = 3;
    d.lhs_mul = TN_HYBRID_ALIGN_CORNERS;
    run_cpu(d);
    expect(TN_B, linear, sizeof linear);
    d.cmd = TN_HYBRID_RESIZE_NEAREST;
    d.lhs_shift = TN_HYBRID_ROUND_PREFER_FLOOR;
    run_cpu(d);
    expect(TN_B, nearest_floor, sizeof nearest_floor);
    d.lhs_shift = TN_HYBRID_ROUND_PREFER_CEIL;
    run_cpu(d);
    expect(TN_B, nearest_ceil, sizeof nearest_ceil);
    /* Single output: PyTorch half_pixel selects input sample zero;
     * half_pixel interpolates at the input center. */
    d.cmd = TN_HYBRID_RESIZE_LINEAR;
    d.lhs_shift = 0;
    d.wout = 1;
    d.lhs_mul = TN_HYBRID_PYTORCH_HALF_PIXEL;
    run_cpu(d);
    expect(TN_B, linear, 4);
    d.lhs_mul = TN_HYBRID_HALF_PIXEL;
    run_cpu(d);
    expect(TN_B, linear + 4, 4);
}

static void test_pad_sub_transpose(void) {
    const int8_t input[] = {1, 2, 3, 99, 4, 5, 6, 99};
    const int8_t padded[] = {-99, -99, -99, -5, 1, 2, 3, -5, 4, 5, 6, -5};
    const int8_t permuted[] = {1, 4, -5, -5, 2, 5, -5, -5, 3, 6, -5, -5};
    memcpy(at(TN_A), input, sizeof input);
    tn_op_desc d = cpu_op(TN_HYBRID_PAD_CONSTANT, TN_A, TN_B, 1, 2, 3);
    d.left = 1;
    d.wout = 3;
    d.clip_min = -99;
    run_cpu(d);
    expect(TN_B, padded, sizeof padded);
    d = cpu_op(TN_HYBRID_TRANSPOSE, TN_A, TN_B, 1, 2, 3);
    d.cout = 2;
    d.wout = 3;
    d.lhs_mul = 0x01020300u; /* N,C,H,W -> N,W,H,C */
    run_cpu(d);
    expect(TN_B, permuted, sizeof permuted);

    const int8_t lhs[] = {-128, -2, 127, 99};
    const int8_t rhs[] = {127, 2, -128, 99};
    const int8_t difference[] = {-128, 0, 127, 3};
    memcpy(at(TN_A), lhs, sizeof lhs);
    memcpy(at(TN_C), rhs, sizeof rhs);
    d = cpu_op(TN_HYBRID_SUB, TN_A, TN_B, 1, 1, 3);
    d.rhs = TN_C;
    d.zx = d.zr = 0;
    d.zy = 3;
    d.lhs_mul = 1;
    d.lhs_shift = 1;
    d.rhs_mul = 1;
    run_cpu(d);
    expect(TN_B, difference, sizeof difference);
}

static void test_pool(void) {
    const int8_t input[] = {-3, 99, 99, 99, 0, 99, 99, 99};
    const int8_t exclude[] = {-2, 7, 7, 7, -2, 7, 7, 7};
    const int8_t include[] = {1, 7, 7, 7, 1, 7, 7, 7};
    const int8_t maximum[] = {0, 7, 7, 7, 0, 7, 7, 7};
    memcpy(at(TN_A), input, sizeof input);
    tn_op_desc d = cpu_op(TN_HYBRID_AVGPOOL, TN_A, TN_B, 1, 2, 1);
    d.zx = d.zy = 7;
    d.left = d.right = 1;
    d.lhs_mul = 3u | (1u << 8);
    d.lhs_shift = 1u | (1u << 8);
    run_cpu(d);
    expect(TN_B, exclude, sizeof exclude);
    d.rhs_shift = 1;
    run_cpu(d);
    expect(TN_B, include, sizeof include);
    d.cmd = TN_HYBRID_MAXPOOL;
    d.rhs_shift = 0;
    run_cpu(d);
    expect(TN_B, maximum, sizeof maximum);
}

static void test_im2col(void) {
    const int8_t input[] = {1, 2, 3, 99, 4, 5, 6, 99};
    const int8_t expanded[] = {-5, -5, -5, 1, 2, 3, -5, -5,
                               1, 2, 3, 4, 5, 6, -5, -5};
    memcpy(at(TN_A), input, sizeof input);
    tn_op_desc d = cpu_op(TN_HYBRID_IM2COL, TN_A, TN_B, 1, 2, 3);
    d.left = 1;
    d.cout = 6;
    d.lhs_mul = 2u | (1u << 8);
    d.lhs_shift = 1u | (1u << 8);
    run_cpu(d);
    expect(TN_B, expanded, sizeof expanded);
    d.cout = 5;
    write_plan(&d, 1, NULL, 0, 0);
    assert(tn_hybrid_validate(sdram) == TN_INVALID);
}

static void test_preflight(void) {
    tn_hybrid_backend backend = {0};
    tn_hybrid_report report;
    tn_op_desc stages[] = {
        cpu_op(TN_HYBRID_PAD_CONSTANT, TN_A, TN_B, 1, 1, 3),
        cpu_op(TN_HYBRID_PAD_CONSTANT, TN_B, TN_C, 1, 1, 3)
    };
    write_plan(stages, 2, NULL, 0, 0);
    at(TN_LIST)[4] = 2; /* version */
    assert(tn_hybrid_validate(sdram) == TN_VERSION);
    write_plan(stages, 2, NULL, 0, 0);
    at(TN_LIST)[20] = 0; /* total_bytes */
    assert(tn_hybrid_validate(sdram) == TN_INVALID);
    write_plan(stages, 2, NULL, 0, 0);
    at(TN_LIST)[28] = 1; /* reserved */
    assert(tn_hybrid_validate(sdram) == TN_INVALID);

    stages[1].y = TN_HYBRID_SDRAM_BASE;
    write_plan(stages, 2, NULL, 0, 0);
    memset(at(TN_B), 33, 4);
    assert(tn_hybrid_execute(sdram, &backend, 100, &report) == TN_INVALID);
    assert(report.stages_completed == 0 && at(TN_B)[0] == 33);

    tn_op_desc large = cpu_op(TN_HYBRID_PAD_CONSTANT, TN_C, TN_B, 200, 200, 4);
    write_plan(&large, 1, NULL, 0, 0);
    assert(tn_hybrid_validate(sdram) == TN_OK);
    write_plan(&large, 1, NULL, 0, TN_HYBRID_F_PARAMS2);
    assert(tn_hybrid_validate(sdram) == TN_INVALID);

    tn_op_desc up = dummy_npu(TN_A, TN_B);
    up.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | TN_UP2;
    up.hin = up.win = 160;
    up.hout = up.wout = 320;
    tn_op_desc seg = npu_stage(0, 1);
    write_plan(&seg, 1, &up, 1, 0);
    assert(tn_hybrid_validate(sdram) == TN_INVALID); /* RTL pixel-count guard */
    seg = npu_stage(1, 1);
    up = dummy_npu(TN_A, TN_B);
    write_plan(&seg, 1, &up, 1, 0);
    assert(tn_hybrid_validate(sdram) == TN_INVALID); /* noncontiguous NPU index */
}

typedef struct {
    uint32_t tick;
    unsigned observed, npu_calls;
    int result;
} test_context;

static uint32_t mock_ticks(void *ctx) { return ((test_context *)ctx)->tick++; }

static int observe_cpu(void *ctx, const tn_op_desc *desc, const uint8_t *memory) {
    test_context *state = ctx;
    assert(desc->cmd == TN_HYBRID_PAD_CONSTANT && memory == sdram);
    state->observed++;
    return TN_OK;
}

static int mock_npu(void *ctx, uint32_t address, uint32_t count,
                    uint32_t timeout, tn_report *report) {
    test_context *state = ctx;
    assert(timeout > 0 && (address & 63u) == 0);
    state->npu_calls++;
    if (state->result) {
        report->status = 4;
        return state->result;
    }
    /* Identity clamp stages, one pixel each, using the physical addresses
     * passed to the callback. The portable runtime aggregates the reports. */
    for (unsigned i = 0; i < count; i++) {
        tn_op_desc d;
        memcpy(&d, at(address + i * 64u), sizeof d);
        assert((d.cmd & 255u) == TN_RELU6);
        memcpy(at(d.y), at(d.x), 4);
    }
    report->status = 2;
    report->index = count - 1;
    report->fetch_clocks = 2u * count;
    report->exec_clocks = 3u * count;
    report->clocks = 6u * count;
    report->read_words = 4u * count;
    report->write_words = count;
    report->clock_hz = 54000000;
    return TN_OK;
}

static void test_scheduler(void) {
    test_context context = {0};
    tn_hybrid_backend backend = {.context = &context, .ticks = mock_ticks, .observe = observe_cpu};
    tn_hybrid_report report;
    tn_op_desc cpu[] = {
        cpu_op(TN_HYBRID_PAD_CONSTANT, TN_A, TN_B, 1, 1, 3),
        cpu_op(TN_HYBRID_PAD_CONSTANT, TN_B, TN_C, 1, 1, 3)
    };
    write_plan(cpu, 2, NULL, 0, 0);
    memset(at(TN_C), 44, 4);
    assert(tn_hybrid_execute(sdram, &backend, 4, &report) == TN_TIMEOUT);
    assert(report.stages_completed == 1 && report.cpu_stages == 1 && context.observed == 1);
    assert(at(TN_C)[0] == 44);

    tn_op_desc mixed[] = {
        npu_stage(0, 2),
        cpu_op(TN_HYBRID_PAD_CONSTANT, TN_A, TN_C, 1, 1, 4),
        npu_stage(2, 1)
    };
    tn_op_desc ops[] = {dummy_npu(TN_A, TN_B), dummy_npu(TN_B, TN_A), dummy_npu(TN_C, TN_B)};
    write_plan(mixed, 3, ops, 3, 0);
    context = (test_context){.result = TN_FAILED};
    backend.ticks = NULL;
    backend.run_npu = mock_npu;
    memset(at(TN_C), 55, 4);
    assert(tn_hybrid_execute(sdram, &backend, 100, &report) == TN_FAILED);
    assert(report.stages_completed == 0 && report.npu.status == 4);
    assert(context.observed == 0 && context.npu_calls == 1 && at(TN_C)[0] == 55);
    context = (test_context){.result = TN_TIMEOUT};
    assert(tn_hybrid_execute(sdram, &backend, 100, &report) == TN_TIMEOUT);
    assert(report.stages_completed == 0 && context.observed == 0 && context.npu_calls == 1);

    const int8_t input[] = {-1, 2, 3, 4};
    context = (test_context){0};
    memcpy(at(TN_A), input, sizeof input);
    assert(tn_hybrid_execute(sdram, &backend, 100, &report) == TN_OK);
    expect(TN_B, input, sizeof input);
    assert(context.npu_calls == 2 && context.observed == 1);
    assert(report.stage_index == 2 && report.stages_completed == 3);
    assert(report.cpu_stages == 1 && report.npu_commands == 3);
    assert(report.npu.status == 2 && report.npu.index == 2 && report.npu.clock_hz == 54000000);
    assert(report.npu.clocks == 18 && report.npu.fetch_clocks == 6 && report.npu.exec_clocks == 9);
    assert(report.npu.read_words == 12 && report.npu.write_words == 3);
}

int main(void) {
    test_resize();
    test_pad_sub_transpose();
    test_pool();
    test_im2col();
    test_preflight();
    test_scheduler();
    puts("PASS hybrid CPU kernels, tail channels, plan bounds, timeout, NPU failure and aggregate reports");
    return 0;
}
