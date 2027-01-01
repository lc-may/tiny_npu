/* Host-only known answers. No simulator, Python, downloaded weights or board. */
#include "tn_model.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint8_t ram[TN_MODEL_BYTES];
static const tn_model model = {ram, sizeof ram};
static tn_model_result r;
static int8_t *const x = (int8_t *)ram + (TN_A - TN_MODEL_BASE);
static int8_t *const y = (int8_t *)ram + (TN_B - TN_MODEL_BASE);
static int8_t *const rhs = (int8_t *)ram + (TN_C - TN_MODEL_BASE);

static tn_op_desc op(unsigned code) {
    tn_op_desc d = {.cmd = TN_ABI_V1 | (1u << TN_STEP_SHIFT) | code,
        .x = TN_A, .y = TN_B, .cin = 4, .cout = 4, .hin = 1, .win = 1, .hout = 1, .wout = 1};
    return d;
}

static void expect(tn_op_desc d, const int8_t *gold, unsigned n, unsigned reads) {
    memset(y, 0x55, n + 4);
    assert(tn_model_step(&model, &d, &r) == 0);
    assert(r.status == 2 && !r.index && r.write_words * 4 == n && r.read_words == reads);
    assert(!memcmp(y, gold, n) && y[n] == 0x55);
}

static void arithmetic(void) {
    tn_op_desc d = op(TN_PW);
    d.weights = TN_MODEL_BASE;
    d.qparams = TN_MODEL_BASE + 128; /* no adjacency assumption */
    memset(ram, 0, 16);
    for (int i = 0; i < 4; ++i) ram[5*i] = 1;
    memcpy(x, (int8_t[]){1,-1,3,-3}, 4);
    tn_qparam q[8] = {{0,1,1},{0,1,1},{0,1,1},{0,1,1}};
    memcpy(ram + 128, q, sizeof q);
    expect(d, (int8_t[]){1,-1,2,-2}, 4, 17);
    d.cmd |= TN_F_ADD;
    d.rhs = TN_C;
    d.lhs_mul = d.rhs_mul = 1;
    d.lhs_shift = d.rhs_shift = 1;
    memcpy(rhs, x, 4);
    expect(d, (int8_t[]){2,-2,3,-3}, 4, 18);
    d.cmd ^= TN_F_ADD;
    q[0] = (tn_qparam){INT32_MAX, 1, 0};
    q[1] = (tn_qparam){INT32_MIN, 1, 0};
    q[2] = q[3] = (tn_qparam){0, INT32_MAX, 0};
    memcpy(ram + 128, q, sizeof q);
    d.zm = 5;
    expect(d, (int8_t[]){-128,127,127,-128}, 4, 17);
    d = op(TN_ADD);
    d.rhs = TN_C;
    d.lhs_mul = d.rhs_mul = INT32_MAX;
    memcpy(rhs, (int8_t[]){1,-1,-3,3}, 4);
    expect(d, (int8_t[]){127,-128,-1,-1}, 4, 2);
    d = op(TN_MUL);
    d.rhs = TN_C;
    d.lhs_mul = 1;
    d.rhs_mul = TN_SCALAR;
    *rhs = -3;
    expect(d, (int8_t[]){-3,3,-9,9}, 4, 2);

    d = op(TN_EW);
    d.rhs = TN_C;
    d.top = TN_EW_SUB | TN_EW_BCAST_C;
    d.lhs_mul = d.rhs_mul = 1;
    memcpy(rhs, (int8_t[]){-3,127,127,127}, 4); /* Ignore RHS channel padding. */
    expect(d, (int8_t[]){4,2,6,0}, 4, 2);

    d = op(TN_GAP);
    d.zx = d.zy = 1;
    d.win = 2;
    memcpy(x, (int8_t[]){0,-2,1,-128,1,-1,2,127}, 8);
    expect(d, (int8_t[]){0,-2,2,-1}, 4, 2);
    d.cmd += TN_AVGPOOL - TN_GAP;
    d.lhs_mul = 0x102;
    expect(d, (int8_t[]){1,-2,2,-1}, 4, 2);
    d = op(TN_SILU);
    d.win = d.wout = 64;
    int8_t gold[256];
    for (int i = 0; i < 256; ++i) {
        x[i] = i - 128;
        gold[i] = (int)round(x[i] / (1.0 + exp(-x[i] / 16.0)));
    }
    expect(d, gold, 256, 64);
    d = op(TN_SOFTMAX);
    d.weights = d.qparams = TN_MODEL_BASE;
    d.cin = d.cout = 5;
    d.zy = -128;
    memset(ram, 0, 1024);
    memset(x, 127, 8);
    memset(x, -128, 5);
    expect(d, (int8_t[]){-128,-128,-128,-128,-128,-128,-128,-128}, 8, 262);
    memset(ram, 255, 4);
    expect(d, (int8_t[]){-77,-77,-77,-77,-77,-128,-128,-128}, 8, 262);
}

static int observe(void *user, uint32_t index, const tn_op_desc *d,
                   const int8_t *data, size_t bytes) {
    unsigned *calls = user;
    assert(index == (*calls)++ && bytes == 4 && d->y == TN_B && data[0] == 3);
    return 0;
}

static void errors(void) {
    tn_op_desc d = op(TN_RELU6);
    d.clip_min = 3; d.clip_max = 5;
    *x = 0;
    tn_op_desc ops[2] = {d, d};
    ops[1].cmd |= TN_F_VIEW;
    ops[1].x = 1;
    memcpy(ram + (TN_LIST - TN_MODEL_BASE), ops, sizeof ops);
    unsigned calls = 0;
    assert(tn_model_run(&model, TN_LIST, 2, &r, observe, &calls) == TN_MODEL_HEADER);
    assert(calls == 1 && r.status == 0x204 && r.index == 1 && r.write_words == 1 && *y == 3);
    const uint32_t last = TN_YOLO_SCRATCH - sizeof d;
    memcpy(ram + (last - TN_MODEL_BASE), &d, sizeof d);
    assert(tn_model_run(&model, last, 1, &r, NULL, NULL) == TN_MODEL_OK);
    assert(tn_model_run(&model, last, 2, &r, NULL, NULL) == TN_MODEL_LIST);
    assert(tn_model_run(&model, TN_YOLO_SCRATCH, 1, &r, NULL, NULL) == TN_MODEL_LIST);
    assert(tn_model_run(&model, TN_LIST + 4, 1, &r, NULL, NULL) == TN_MODEL_LIST);
    assert(tn_model_run(&model, TN_LIST, UINT32_MAX, &r, NULL, NULL) == TN_MODEL_LIST);
    assert(tn_model_run(&model, TN_LIST, 0, &r, NULL, NULL) == TN_MODEL_LIST);
    assert(r.status == 0x104 && !r.read_words && !r.write_words);
    d.x++;
    assert(tn_model_step(&model, &d, &r) == TN_MODEL_ADDRESS && r.status == 0x304);
    d.x = d.y;
    assert(tn_model_step(&model, &d, &r) == TN_MODEL_EXEC && r.status == 0x404);
    d = op(TN_UP2);
    d.hin = d.win = 224;
    d.hout = d.wout = 448;
    d.cin = d.cout = 8; /* output exceeds the full slot, even if opix wraps */
    assert(tn_model_check(&d) == TN_MODEL_EXEC);
    d = op(TN_EW + 1);
    assert(tn_model_check(&d) == TN_MODEL_HEADER);
    d = op(TN_FC);
    d.weights = TN_MODEL_BASE;
    d.qparams = TN_MODEL_BASE + 32;
    d.cout = 5; d.zy = 17;
    memset(ram, 0, 128);
    expect(d, (int8_t[]){0,0,0,0,0,17,17,17}, 8, 33);
    ram[127] = 1; /* illegal shift in last padding lane of second OC4 */
    memset(y, 99, 8);
    assert(tn_model_step(&model, &d, &r) == TN_MODEL_EXEC);
    assert(r.write_words == 1 && r.read_words == 33 && y[3] == 0 && y[4] == 99);
    d.qparams = TN_PARAM2;
    assert(tn_model_check(&d) == TN_MODEL_EXEC);
    d.weights = TN_PARAM2 + 128;
    assert(tn_model_check(&d) == TN_MODEL_OK);
    tn_model small = {ram, sizeof ram - 1};
    assert(tn_model_step(&small, &d, &r) == TN_MODEL_INVALID);
}

static void layouts(void) {
    tn_model_sizes sizes;
    tn_op_desc d = op(TN_EW);
    d.rhs = TN_C;
    d.cin = d.cout = 8;
    d.win = d.wout = 2;
    d.top = TN_EW_ADD | TN_EW_BCAST_C | TN_EW_BCAST_W;
    d.lhs_mul = d.rhs_mul = 1;
    assert(tn_model_layout(&d, &sizes) == TN_MODEL_OK);
    assert(sizes.x == 16 && sizes.y == 16 && sizes.rhs == 4);
    d.top = TN_EW_MAX + 1;
    assert(tn_model_check(&d) == TN_MODEL_EXEC);

    d = op(TN_PW);
    d.cmd |= TN_F_VIEW;
    d.x += 4; d.y += 8;
    d.lhs_mul = 8; d.lhs_shift = 12;
    d.weights = TN_MODEL_BASE; d.qparams = TN_MODEL_BASE + 16;
    assert(tn_model_layout(&d, &sizes) == TN_MODEL_OK);
    assert(sizes.x == 8 && sizes.y == 12 && !sizes.rhs);
    assert(sizes.weights == 16 && sizes.qparams == 4 * sizeof(tn_qparam));
    d.y += 4;
    assert(tn_model_layout(&d, &sizes) == TN_MODEL_EXEC);
}

static void windows(void) {
    tn_op_desc d = op(TN_BILINEAR2);
    d.win = 2; d.wout = 4; d.hout = 2; d.zx = d.zy = -17;
    const int8_t row[] = {-128, 127, 0, 0, -64, 64, -1, 1, 1, 0, -1, 1, 1, 0, -1, 1};
    memcpy(x, row, 4); memcpy(x+4, row+8, 4);
    assert(tn_model_step(&model, &d, &r) == 0 && r.read_words == 2 && r.write_words == 8);
    assert(!memcmp(y, row, 16) && !memcmp(y+16, row, 16));
    d.cmd = op(TN_UP2).cmd;
    assert(!tn_model_step(&model, &d, &r) && r.read_words == 2 && r.write_words == 8);
    for (int i = 0; i < 8; ++i) assert(!memcmp(y + 4*i, x + 4*((i/2)%2), 4));
    d.cmd = op(TN_BILINEAR2).cmd;
    d.lhs_mul = 1;
    assert(tn_model_check(&d) == TN_MODEL_EXEC);
    d.lhs_mul = 0; d.win = 128; d.wout = 256; d.cin = d.cout = 64;
    assert(tn_model_check(&d) == TN_MODEL_EXEC);
    d = op(TN_MAXPOOL);
    d.cmd += 1u << TN_STEP_SHIFT;
    d.hin = d.win = 6; d.hout = d.wout = 2; d.lhs_mul = 0x303;
    memset(x, -128, 144); x[4 * (2 * 6 + 2)] = 127;
    assert(!tn_model_step(&model, &d, &r) && r.read_words == 25);
    for (int i = 0; i < 16; ++i) assert(y[i] == (i%4 ? -128 : 127));
}

static void dense_rows(void) {
    tn_op_desc d = op(TN_DENSE3);
    d.hin = d.hout = d.win = d.wout = 32;
    d.cin = d.cout = 16;
    d.top = d.left = d.right = d.bottom = 1;
    d.weights = TN_MODEL_BASE;
    d.qparams = TN_MODEL_BASE + 9*16*16;
    memset(ram, 0, 9*16*16 + 16*sizeof(tn_qparam));
    assert(!tn_model_step(&model, &d, &r) && r.read_words == 7216 && r.write_words == 4096);
    // Stride 2 also accepts symmetric leading pads.
    d.cmd += 1u << TN_STEP_SHIFT;
    d.hout = d.wout = 16;
    assert(!tn_model_step(&model, &d, &r) && r.read_words == 4096 + 2*4*(144+12));
}

static void window_fusion(void) {
    tn_op_desc d = op(TN_DENSE3);
    d.win = 3;
    d.weights = TN_MODEL_BASE;
    d.qparams = TN_MODEL_BASE + 32;
    d.cmd |= TN_F_ADD | TN_F_RELU6 | TN_F_SILU;
    d.rhs = TN_C;
    d.lhs_mul = d.rhs_mul = 1;
    d.clip_min = -16; d.clip_max = 32;
    assert(!tn_window_config(&d, 1, 2, 1, 2, 1, 2));
    assert(d.hout == 1 && d.wout == 1 && d.reserved == 0x301);
    assert(tn_model_check(&d) == TN_MODEL_OK);
    const tn_op_desc original = d;
    assert(tn_window_config(&d, 1, 2, 1, 2, 1, 3) == -1);
    assert(!memcmp(&d, &original, sizeof d));

    /* Sum the first and third pixels. Saturate to INT8 before the skip.
       After ADD the codes are 17, -8, 50, -40. Clip before Q4.4 SiLU. */
    memcpy(x, (int8_t[]){90,-100,40,0, 99,99,99,99, 90,-100,10,0}, 12);
    memcpy(rhs, (int8_t[]){-110,120,0,-40}, 4);
    memset(ram, 0, 32);
    for (int i = 0; i < 4; ++i) ram[5*i] = ram[16+5*i] = 1;
    const tn_qparam q[4] = {{0,1,0},{0,1,0},{0,1,0},{0,1,0}};
    memcpy(ram + 32, q, sizeof q);
    assert(!tn_model_step(&model, &d, &r) && r.read_words == 23 && r.write_words == 1);
    assert(!memcmp(y, (int8_t[]){13,-3,28,-4}, 4));
}

int main(void) {
    layouts();
    window_fusion();
    dense_rows();
    windows();
    arithmetic();
    errors();
    puts("PASS TinyNPU P7 C11: layouts, arithmetic, SiLU 256/256, tail lanes, DMA counts, list and error handling");
}
