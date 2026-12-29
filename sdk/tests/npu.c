// UART acceptance test for -Npu. Runs in CPU SRAM before starting FreeRTOS.
// Only TN_A/B/C, the model parameter area and the descriptor list are written.
#include "tiny_npu.h"
#include "board.h"
#include "soc_map.h"
#include "npu_vectors.h"
#include <string.h>

#define NOW (*(volatile uint32_t *)TIMER_BASE)
#define LEN(a) (sizeof(a)/sizeof((a)[0]))
static uint32_t seed;
static uint32_t elapsed;
static tn_report rpt;
static uint32_t prng(void) {
    seed=1664525u*seed+1013904223u;
    return seed;
}
static void number(uint32_t n) {
    char text[11];
    unsigned i=0;
    do { text[i++]='0'+n%10; n/=10; } while(n);
    while(i) uart_putc(text[--i]);
}
static void field(const char *s,uint32_t n) { uart_puts(s); number(n); }
static void line(void) { uart_puts("\r\n"); }
static void fail(const char *msg,uint32_t at,uint32_t exp,uint32_t got) {
    uart_puts("NPU FAIL "); uart_puts(msg);
    field(" at=",at); field(" expected=",exp); field(" got=",got);
    field(" status=",rpt.status); field(" index=",rpt.index); line();
    board_panic();
}
static void run(unsigned count) {
    uint32_t start=NOW;
    int rc=tn_submit(TN_LIST,count);
    if (!rc) rc=tn_wait(270000000u,&rpt);
    elapsed=NOW-start;
    if (rc) fail("IPC",count,0,-rc);
    if (rpt.clocks!=rpt.exec_clocks+rpt.fetch_clocks+count ||
        rpt.index+1!=count) fail("counter",rpt.index,count,rpt.clocks);
}
static void metrics(const char *name) {
    uart_puts(name);
    field(" cycles=",rpt.clocks); field(" fetch=",rpt.fetch_clocks);
    field(" exec=",rpt.exec_clocks); field(" rd_words=",rpt.read_words);
    field(" wr_words=",rpt.write_words);
    field(" npu_hz=",rpt.clock_hz); field(" cpu_ticks=",elapsed); line();
}
static tn_op_desc get_op(const uint32_t raw[16]) {
    tn_op_desc d;
    memcpy(&d,raw,sizeof d);
    return d;
}
static void set_list(const uint32_t words[][16],unsigned n) {
    volatile uint32_t *p=(volatile uint32_t *)TN_LIST;
    for(unsigned i=0;i<n;i++) for(unsigned j=0;j<16;j++) *p++=words[i][j];
}
static void image(const uint32_t first[16]) {
    tn_op_desc d=get_op(first);
    seed=12345;
    volatile int8_t *x=(volatile int8_t *)d.x;
    for(unsigned i=0;i<d.hin*d.win*4u;i++) x[i]=(int)(prng()>>24)-128;
}
static void parameters(const uint32_t list[][16],unsigned n) {
    // Mirror dv/npu_vectors.c in exactly the reference generator's order.
    image(list[0]);
    for(unsigned i=0;i<n;i++) {
        tn_op_desc d=get_op(list[i]);
        if (!d.weights) continue;
        unsigned k=(d.cmd&255)==TN_CONV3?27:(d.cmd&255)==TN_DW?9:d.cin;
        unsigned channels=(d.cout+3u)&~3u;
        volatile int8_t *w=(volatile int8_t *)d.weights;
        volatile tn_qparam *q=(volatile tn_qparam *)d.qparams;
        for(unsigned j=0;j<k*channels;j++) w[j]=(int)(prng()%7)-3;
        for(unsigned c=0;c<channels;c++) {
            q[c].bias=c<d.cout ? (int)(prng()%513)-256 : 0;
            q[c].mul=c<d.cout ? 1+c%3 : 0;
            q[c].shift=c<d.cout ? 3u+(k>32)+(k>128)+(k>512) : 0;
        }
    }
}
static void check_identity(void) {
    tn_op_desc d=get_op(fused[3]);
    d.hin=d.hout=1; d.win=d.wout=4; d.cout=8;
    d.zx=d.zm=d.zy=0;
    d.cmd=TN_ABI_V1|(1u<<16)|TN_PW;
    d.weights=0x30380000; d.qparams=d.weights+64;
    volatile int8_t *x=(volatile int8_t *)d.x;
    volatile int8_t *y=(volatile int8_t *)d.y;
    volatile int8_t *w=(volatile int8_t *)d.weights;
    volatile tn_qparam *q=(volatile tn_qparam *)d.qparams;
    for(unsigned i=0;i<32;i++) { x[i]=i+1; y[i]=-1; }
    for(unsigned c=0;c<8;c++) {
        for(unsigned k=0;k<8;k++) w[(c/4*8+k)*4+c%4]=c==k;
        q[c].bias=0; q[c].mul=1; q[c].shift=0;
    }
    memcpy((void *)TN_LIST,&d,sizeof d);
    // Detect bad SDRAM byte lanes independently of the first MAC tap.
    for (unsigned i=0;i<32;i++)
        if (x[i]!=(int)i+1) fail("input",i,i+1,(uint8_t)x[i]);
    for (unsigned c=0;c<8;c++) for (unsigned k=0;k<8;k++) {
        unsigned idx=(c/4*8+k)*4+c%4;
        if (w[idx]!=(c==k)) fail("weights",idx,c==k,(uint8_t)w[idx]);
    }
    run(1);
    if (rpt.read_words!=48 || rpt.write_words!=8)
        fail("identity DMA",rpt.write_words,48,rpt.read_words);
    for(unsigned i=0;i<32;i++) {
        int actual=y[i];
        if (actual!=(int)i+1) {
            metrics("IDENTITY");
            for(unsigned j=0;j<32;j++) field(" ",(uint8_t)y[j]);
            line();
            fail("identity",i,i+1,(uint8_t)actual);
        }
    }
    uart_puts("IDENTITY PASS 4x8\r\n");
    // A one-word shift in an OC4 parameter run changes the output even
    // with every weight zero. Exercise positive and negative rounding.
    for(unsigned c=0;c<8;c++) {
        q[c].bias=(int)c-4; q[c].mul=3; q[c].shift=1;
        for(unsigned k=0;k<8;k++) w[(c/4*8+k)*4+c%4]=0;
    }
    run(1);
    static const int8_t expect[8]={-6,-5,-3,-2,0,2,3,5};
    for(unsigned i=0;i<32;i++) if (y[i]!=expect[i%8])
        fail("qparams",i,(uint8_t)expect[i%8],(uint8_t)y[i]);
    uart_puts("QPARAM PASS 4x8\r\n");
}
static void check_pw(void) {
    // s2.1.expand: 2304 pixels, K=8, 48 channels, crosses the 16 KiB tile.
    tn_op_desc d=get_op(fused[3]);
    if ((d.cmd&0x3ff)!=(TN_PW|TN_F_RELU6) || d.cin!=8 || d.cout!=48 ||
        d.hin!=48 || d.win!=48) fail("fixture",3,8,d.cin);
    volatile int8_t *x=(volatile int8_t *)d.x;
    volatile int8_t *y=(volatile int8_t *)d.y;
    volatile const int8_t *w=(volatile const int8_t *)d.weights;
    volatile const tn_qparam *q=(volatile const tn_qparam *)d.qparams;
    for(unsigned i=0;i<48*48*8;i++) x[i]=(int)((prng()>>24)&255)-128;
    for(unsigned i=0;i<48*48*48;i++) y[i]=-128;
    set_list(fused+3,1); run(1);
    metrics("PW");
    // X plus two tiles of 12 groups of (8 weights + 12 quantization words).
    if (rpt.read_words!=5088 || rpt.write_words!=27648)
        fail("PW DMA",rpt.write_words,5088,rpt.read_words);
    uint32_t low=0,high=0,start=NOW;
    for(unsigned p=0;p<48*48;p++) {
        for(unsigned c=0;c<48;c++) {
            int32_t a=q[c].bias;
            for(unsigned k=0;k<8;k++)
                a+=((int)x[p*8+k]-d.zx)*(int)w[((c/4)*8+k)*4+c%4];
            // This fixture has K=8, |bias|<=256, |w|<=3, mul<=3.
            int32_t v=a*(int)q[c].mul;
            unsigned s=q[c].shift;
            int32_t rounded=((v<0?-v:v)+(1<<(s-1)))>>s;
            int32_t want=(v<0?-rounded:rounded)+d.zm;
            if (want<=d.clip_min) { want=d.clip_min; low++; }
            if (want>=d.clip_max) { want=d.clip_max; high++; }
            int32_t got=y[p*48+c];
            if (got!=want) fail("PW",p*48+c,(uint8_t)want,(uint8_t)got);
        }
    }
    uint32_t check_time=NOW-start;
    if (!low || !high) fail("clip",0,1,0);
    field("PW PASS bytes=",48*48*48); field(" lo=",low); field(" hi=",high);
    field(" cpu_check_cycles=",check_time); line();
}
static void verify_nodes(const uint32_t list[][16], const uint32_t *hash, unsigned n) {
    image(list[0]);
    for(unsigned i=0;i<n;i++) {
        tn_op_desc d=get_op(list[i]);
        set_list(list+i,1);
        run(1);
        if (list==full) {
            field("MB224 index=",i);
            field(" op=",d.cmd&255);
            metrics("");
        }
        volatile const uint8_t *y=(volatile const uint8_t *)d.y;
        unsigned bytes=d.hout*d.wout*((d.cout+3u)&~3u);
        uint32_t h=2166136261u;
        for(unsigned j=0;j<bytes;j++) h=(h^y[j])*16777619u;
        if (h!=hash[i]) fail("tensor",i,hash[i],h);
    }
    field("NODES PASS count=",n); line();
}
static void inference(const uint32_t list[][16],const int8_t *expected,
                      unsigned n,const char *name) {
    image(list[0]);
    set_list(list,n);
    tn_op_desc last=get_op(list[n-1]);
    run(n);
    metrics(name);
    volatile const int8_t *y=(volatile const int8_t *)last.y;
    for(unsigned i=0;i<((last.cout+3u)&~3u);i++) {
        if (y[i]!=expected[i]) fail("logit",i,(uint8_t)expected[i],(uint8_t)y[i]);
    }
    if (last.cout>10) { field("LOGITS PASS count=",last.cout); line(); return; }
    uart_puts("LOGITS");
    for(unsigned i=0;i<10;i++) {
        int v=y[i]; uart_putc(' ');
        if (v<0) { uart_putc('-'); v=-v; }
        number(v);
    }
    line();
}
void tn_board_test(void) {
    uart_puts("TN v1 96x96 a0.35 synthetic INT8\r\n");
    led_write(1);
    check_identity();
    parameters(fused,LEN(fused));
    check_pw();
    led_write(2);
    verify_nodes(fused,fused_expected,LEN(fused));
    verify_nodes(unfused,unfused_expected,LEN(unfused));
    led_write(4);
    inference(fused,fused_logits,LEN(fused),"FUSED54");
    inference(unfused,unfused_logits,LEN(unfused),"EXPLICIT99");
    uart_puts("TN v1 224x224 a1.00 synthetic INT8\r\n");
    led_write(8);
    parameters(full,LEN(full));
    verify_nodes(full,full_expected,LEN(full));
    for(unsigned i=0;i<3;i++) inference(full,full_logits,LEN(full),"FULL54");
    uart_puts("NPU PASS\r\n");
}
