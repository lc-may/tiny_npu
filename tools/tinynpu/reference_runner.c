/* Packed TinyNPU or TNHY program. stdout is the final 8 MiB SDRAM image.
 * TRACE contains every intermediate tensor in execution order, including tails. */
#include "tn_model.h"
#include "tiny_npu_hybrid.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t ram[TN_MODEL_BYTES];
#ifdef TN_P6
static const tn_model model = {ram, sizeof ram, TN_MODEL_P6};
#elif defined(TN_P5)
static const tn_model model = {ram, sizeof ram, TN_MODEL_P5};
#elif defined(TN_DENSE_ROWS)
static const tn_model model = {ram, sizeof ram, TN_MODEL_P4_DENSE};
#elif defined(TN_STREAM_OPS)
static const tn_model model = {ram, sizeof ram, TN_MODEL_P3_STREAM};
#elif defined(TN_WINDOW_FAST)
static const tn_model model = {ram, sizeof ram, TN_MODEL_P2_WINDOW};
#elif defined(TN_P0_TILE)
static const tn_model model = {ram, sizeof ram, TN_MODEL_P0_TILE};
#else
static const tn_model model = {ram, sizeof ram, TN_MODEL_FULL_PIPE};
#endif

static size_t read_region(const char *path, uint32_t address, size_t capacity) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); exit(EXIT_FAILURE); }
    size_t n = fread(ram + (address - TN_MODEL_BASE), 1, capacity, file);
    if (fgetc(file) != EOF || ferror(file) || fclose(file)) {
        fprintf(stderr, "cannot read %s within %zu bytes\n", path, capacity);
        exit(EXIT_FAILURE);
    }
    return n;
}

static int trace_tensor(void *context, uint32_t index, const tn_op_desc *desc,
                        const int8_t *output, size_t bytes) {
    (void)index;
    (void)desc;
    return fwrite(output, 1, bytes, context) == bytes ? 0 : TN_FAILED;
}

static int trace_cpu(void *context, const tn_op_desc *d, const uint8_t *memory) {
    size_t bytes = (size_t)d->hout * d->wout * ((d->cout + 3u) & ~3u);
    return trace_tensor(context, 0, d, (const int8_t *)memory + (d->y - TN_MODEL_BASE), bytes);
}

static int run_npu(void *context, uint32_t address, uint32_t count,
                   uint32_t timeout, tn_report *report) {
    (void)timeout;
    tn_model_result r;
    int err = tn_model_run(&model, address, count, &r, trace_tensor, context);
    *report = (tn_report){.status = r.status, .index = r.index,
                          .read_words = r.read_words, .write_words = r.write_words};
    if (err) {
        fprintf(stderr, "NPU command %u failed: error=%d status=0x%x\n", r.index, err, r.status);
        return TN_FAILED;
    }
    return TN_OK;
}

static int check_params(uint32_t address, unsigned count, size_t bank1, size_t bank2) {
    for (unsigned i = 0; i < count; ++i) {
        tn_op_desc d;
        memcpy(&d, ram + (address - TN_MODEL_BASE) + i * sizeof d, sizeof d);
        tn_model_sizes n;
        int err = tn_model_layout(model.profile, &d, &n);
        if (err) {
            fprintf(stderr, "NPU command %u (0x%08x): error=%d\n", i, d.cmd, err);
            return -1;
        }
        size_t limit = d.weights >= TN_PARAM2 ? TN_PARAM2 + bank2 : TN_MODEL_BASE + bank1;
        if ((n.weights && d.weights + n.weights > limit) ||
            (n.qparams && d.qparams + n.qparams > limit)) {
            fprintf(stderr, "NPU command %u: truncated parameter file\n", i);
            return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: reference_runner CMD PARAMS PARAMS2 INPUT TRACE [RHS]\n");
        return EXIT_FAILURE;
    }
    memset(ram, 0xa5, sizeof ram);
    size_t length = read_region(argv[1], TN_LIST, TN_YOLO_SCRATCH - TN_LIST);
    if (!length || length % sizeof(tn_op_desc)) {
        fprintf(stderr, "command length must be a positive multiple of 64\n");
        return EXIT_FAILURE;
    }
    size_t bank1 = !strcmp(argv[2], "-") ? 0 : read_region(argv[2], TN_MODEL_BASE, TN_A - TN_MODEL_BASE);
    size_t bank2 = !strcmp(argv[3], "-") ? 0 : read_region(argv[3], TN_PARAM2, TN_LIST - TN_PARAM2);
    const uint8_t *plan = ram + (TN_LIST - TN_MODEL_BASE);
    tn_hybrid_header header;
    memcpy(&header, plan, sizeof header);
    int hybrid = header.magic == TN_HYBRID_MAGIC;
    tn_op_desc first;
    uint32_t address = TN_LIST, count = length / sizeof first;
    if (hybrid) {
        if (argc == 7 || header.total_bytes != length || tn_hybrid_validate(ram) != TN_OK) {
            fprintf(stderr, "invalid hybrid plan or extra RHS\n");
            return EXIT_FAILURE;
        }
        address += header.desc_offset;
        count = header.npu_count;
        memcpy(&first, plan + sizeof header, sizeof first);
        if (first.cmd == TN_HYBRID_NPU) memcpy(&first, plan + header.desc_offset, sizeof first);
        if (tn_tensor_base(&first, first.x) != TN_A) return EXIT_FAILURE;
    } else {
        memcpy(&first, plan, sizeof first);
    }
    if (check_params(address, count, bank1, bank2)) return EXIT_FAILURE;
    size_t pitch = (first.cmd & TN_F_VIEW) ? first.lhs_mul : ((first.cin + 3u) & ~3u);
    size_t input = (size_t)first.hin * first.win * pitch;
    if (input > TN_B - TN_A || read_region(argv[4], tn_tensor_base(&first, first.x), input) != input) {
        fprintf(stderr, "invalid input size\n");
        return EXIT_FAILURE;
    }
    if (!hybrid) {
        tn_model_sizes sizes;
        if (tn_model_layout(model.profile, &first, &sizes)) return EXIT_FAILURE;
        size_t needed = first.x == first.rhs ? 0 : sizes.rhs;
        if ((argc == 7) != (needed != 0) ||
            (needed && read_region(argv[6], first.rhs, needed) != needed)) {
            fprintf(stderr, "expected %zu bytes of external RHS\n", needed);
            return EXIT_FAILURE;
        }
    }
    FILE *trace = fopen(argv[5], "wb");
    if (!trace) { perror(argv[5]); return EXIT_FAILURE; }
    tn_report stats = {0};
    int rc;
    if (hybrid) {
        tn_hybrid_backend backend = {.context = trace, .run_npu = run_npu, .observe = trace_cpu};
        tn_hybrid_report report;
        rc = tn_hybrid_execute(ram, &backend, 0x7fffffffu, &report);
        if (rc || report.stages_completed != header.stage_count) {
            fprintf(stderr, "hybrid execution failed: rc=%d stage=%u\n", rc, report.stage_index);
            rc = TN_FAILED;
        }
        stats = report.npu;
    } else {
        rc = run_npu(trace, TN_LIST, count, 0, &stats);
    }
    if (fclose(trace) || rc) return EXIT_FAILURE;
    if (getenv("TN_MODEL_STATS"))
        fprintf(stderr, "%u %u %u %u\n", stats.status, stats.index, stats.read_words, stats.write_words);
    if (fwrite(ram, 1, sizeof ram, stdout) != sizeof ram || fflush(stdout)) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
