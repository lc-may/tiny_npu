/* Replay the pinned ESP-DL P4 MobileNetV2 sample. See docs/npu/v2/mobilenetv2_zh.md.
 * Sizes and locations below come from this package's plan.json, not a generic loader. */
#include "tn2_model.h"

#include <stdio.h>
#include <string.h>

enum { WORDS = 585, STEPS = 62, CLASSES = 1000 };
static uint8_t sdram[TN_MODEL_BYTES];
static uint32_t stream[WORDS];
static tn_op_desc decoded[STEPS];

static FILE *open_part(const char *dir, const char *name) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) perror(path);
    return f;
}

static int at_end(FILE *f) {
    return fgetc(f) == EOF && !ferror(f);
}

static int load(const char *dir, const char *name, void *dest, size_t bytes) {
    FILE *f = open_part(dir, name);
    if (!f) return 0;
    int ok = fread(dest, 1, bytes, f) == bytes && at_end(f);
    fclose(f);
    if (!ok) fprintf(stderr, "%s: expected %zu bytes\n", name, bytes);
    return ok;
}

static const char *op_name(unsigned op) {
    switch (op) {
    case TN_CONV3: return "CONV3";
    case TN_DW:    return "DW";
    case TN_PW:    return "PW";
    case TN_LUT:   return "LUT";
    case TN_ADD:   return "ADD";
    case TN_GAP:   return "GAP";
    case TN_FC:    return "FC";
    default:       return NULL;
    }
}

typedef struct {
    FILE *reference;
    const tn_model_result *result;
    uint32_t reads, writes;
    size_t offset;
} trace_context;

static int trace(void *user, uint32_t index, const tn_op_desc *d, const int8_t *y, size_t bytes) {
    trace_context *ctx = user;
    const char *op = op_name(d->cmd & 255u);
    if (!op || index >= STEPS || memcmp(d, &decoded[index], sizeof *d) || bytes < 4) {
        fprintf(stderr, "unexpected descriptor at launch %u\n", index);
        return 1;
    }

    /* Compare before the next launch can overwrite this slot. The CRC is just
     * a convenient identifier for external comparisons, never the pass criterion. */
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < bytes; ++i) {
        int expected = fgetc(ctx->reference);
        uint8_t got = (uint8_t)y[i];
        if (expected != got) {
            fprintf(stderr, "launch %u Y[%zu] trace[%zu]: expected %d, got %u\n",
                    index, i, ctx->offset + i, expected, got);
            return 1;
        }
        crc ^= got;
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }

    const tn_model_result *r = ctx->result;
    printf("%u,%s,0x%08x,0x%08x,0x%08x,0x%08x,0x%08x,0x%08x,"
           "%u,%u,%u,%u,%u,%u,%u,%u,%zu,%zu,%d,%d,%d,%d,%08X\n",
           index, op, d->cmd, d->x, d->rhs, d->y, d->weights, d->qparams,
           d->hin, d->win, d->cin, d->hout, d->wout, d->cout,
           r->read_words - ctx->reads, r->write_words - ctx->writes,
           ctx->offset, bytes, y[0], y[1], y[2], y[3], ~crc);
    ctx->reads = r->read_words;
    ctx->writes = r->write_words;
    ctx->offset += bytes;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s PACKAGE_DIR\n", argv[0]);
        return 1;
    }
    const char *dir = argv[1];
    int8_t gold[CLASSES];
    if (!load(dir, "model.params", sdram, 3687456) ||
        !load(dir, "sample_0.cmd.rgbx", sdram + (TN_A - TN_MODEL_BASE), 224 * 224 * 4) ||
        !load(dir, "sample_0.cmd", stream, sizeof stream) ||
        !load(dir, "sample_0.gold", gold, sizeof gold))
        return 1;
    memcpy(sdram + (TN_LIST - TN_MODEL_BASE), stream, sizeof stream);

    uint32_t count = 0;
    int rc = tn2_decode(stream, WORDS, decoded, STEPS, &count);
    if (rc || count != STEPS || decoded[STEPS - 1].y != 0x30770000u) {
        fprintf(stderr, "wrong stream: decode=%d count=%u\n", rc, count);
        return 1;
    }

    tn_model model = {sdram, sizeof sdram};
    tn_model_result result;
    trace_context ctx = {.reference = open_part(dir, "sample_0.reference.tensors"), .result = &result};
    if (!ctx.reference) return 1;
    puts("index,op,c_cmd,x,rhs,y,weights,qparams,hin,win,cin,hout,wout,cout,"
         "read_words,write_words,trace_offset,bytes,y0,y1,y2,y3,crc32");
    rc = tn2_model_run(&model, TN_LIST, WORDS, &result, trace, &ctx);
    int complete = at_end(ctx.reference);
    fclose(ctx.reference);
    fprintf(stderr, "rc=%d status=%u index=%u reads=%u writes=%u trace_bytes=%zu\n",
            rc, result.status, result.index, result.read_words, result.write_words, ctx.offset);
    if (rc || !complete || result.status != 2 || result.index != STEPS - 1 ||
        result.read_words != 4111128 || result.write_words != 1698322 || ctx.offset != 6793288)
        return 1;

    const int8_t *scores = (const int8_t *)(sdram + (decoded[STEPS - 1].y - TN_MODEL_BASE));
    if (memcmp(scores, gold, sizeof gold)) {
        fprintf(stderr, "final SDRAM output differs from sample_0.gold\n");
        return 1;
    }
    int best = 0;
    for (int i = 1; i < CLASSES; ++i)
        if (scores[i] > scores[best]) best = i;
    fprintf(stderr, "PASS top1_index=%d score_s8=%d\n", best, scores[best]);
    return fflush(stdout) || ferror(stdout);
}
