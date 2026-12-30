// Verilator driver. Independent data store with deterministic request stalls
// and variable response latency. Only the scalar side sees the golden result.
#ifdef TN_STREAM
#include "Vtb_tn_stream.h"
using Vapb_tiny_npu = Vtb_tn_stream;
#else
#include "Vapb_tiny_npu.h"
#endif
#include "verilated.h"
#define TN_REFERENCE_LIB
#include "../evaluation/npu/operators/reference.c"
#ifdef TN_CHECK_MODEL
#include <algorithm>
#include "tn_model.h"
#ifdef TN_P6
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P6};
#elif defined(TN_P5)
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P5};
#elif defined(TN_DENSE_ROWS)
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P4_DENSE};
#elif defined(TN_STREAM_OPS)
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P3_STREAM};
#elif defined(TN_WINDOW_FAST)
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P2_WINDOW};
#elif defined(TN_P0_TILE)
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_P0_TILE};
#else
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram, TN_MODEL_FULL_PIPE};
#endif
#endif
#ifdef TN_HYBRID
#include "tiny_npu_hybrid.h"
#endif
static Vapb_tiny_npu dut;
static uint8_t mem[sizeof ram];
static unsigned clocks,waits;
static uint32_t read_data;
static bool writable(unsigned off) {
#ifdef TN_YOLO
    if (off>=TN_YOLO_SCRATCH-BASE && off<sizeof mem) return true;
#endif
    return off>=PARAM_END-BASE && off<LIST-BASE;
}

static void edge() {
    ++clocks;
    dut.clk=0;
#ifdef TN_STREAM
    static int row=-1,pipe[2]={-1,-1};
    static unsigned last_ref;
    dut.eval();
    int off=-1;
#ifdef TN_MEM_BL4
    // Model sequential wrap and interrupted bursts at the pins. Read DQM
    // follows the same two-clock pipeline as the CAS=2 data.
    static int index, beats, last_column;
    static bool writing, configured;
    if (dut.rst_n) {
        switch (dut.cmd) {
            case 0: assert(dut.a==0x22); configured=true; break;
            case 1: assert(row==-1); last_ref=clocks; break;
            case 2: assert(!beats); row=-1; break;
            case 3: assert(row==-1 && configured); row=(dut.ba<<11)|dut.a; break;
            case 4:
            case 5:
                assert(row>=0 && (row>>11)==dut.ba && !(dut.a&1024));
                assert(clocks-last_column>=2);
                last_column=clocks;
                index=row*256+(dut.a&255);
                beats=4; writing=dut.cmd==4;
                break;
            default: assert(dut.cmd==7);
        }
        if (beats) {
            if (!dut.mask) {
                if (writing) {
                    assert(writable(index*4));
                    uint32_t value=dut.dq_out;
                    memcpy(mem+index*4,&value,4);
                } else off=index*4;
            } else assert(dut.mask==15);
            index=(index&~3)|((index+1)&3);
            --beats;
        }
    }
#else
    if (dut.rst_n) switch(dut.cmd) {
        case 3: assert(row==-1); row=(dut.ba<<11)|dut.a; break;
        case 4:
        case 5: {
            assert(row>=0 && (row>>11)==dut.ba && dut.mask==0);
            off=(row*256+(dut.a&255))*4;
            if (dut.cmd==4) {
                assert(writable(off));
                uint32_t t=dut.dq_out;
                memcpy(mem+off,&t,4);
                off=-1;
            }
            if (dut.a&1024) row=-1;
            break;
        }
        case 1: assert(row==-1); last_ref=clocks; break;
    }
#endif
    if (last_ref) assert(clocks-last_ref<450);
    dut.dq_en=(pipe[0]>=0);
    if (dut.dq_en) memcpy(&read_data,mem+pipe[0],4);
    dut.dq_in=read_data;
#ifdef TN_MEM_BL4
    // This edge already sampled DQ. Present the next word for the next
    // falling edge (two SDRAM edges from the corresponding command).
    pipe[0]=off;
#else
    pipe[0]=pipe[1]; pipe[1]=off;
#endif
    dut.eval();
#else
    static unsigned left,ptr,step;
    dut.dma_ready=(!waits && clocks%7!=0);
    dut.dma_done=waits==1;
    dut.dma_rdata=read_data;
    dut.eval();
    if (waits && !--waits && left) {
        memcpy(&read_data,mem+ptr,4); ptr+=step; left--;
        waits=1+(clocks%7==0);
    }
    if (dut.dma_valid && dut.dma_ready) {
        uint32_t offset=dut.dma_word*4;
        assert(offset<sizeof mem);
        if (dut.dma_write) {
            assert(writable(offset));
            uint32_t t=dut.dma_wdata;
            memcpy(mem+offset,&t,4);
        } else {
            assert(dut.dma_count>0);
            left=dut.dma_count-1; step=dut.dma_stride*4; ptr=offset+step;
            memcpy(&read_data,mem+offset,4);
        }
        waits=1+(clocks%4);
    }
#endif
    dut.clk=1;
    dut.eval();
}
static unsigned read_reg(unsigned addr) {
    dut.addr=addr;
    dut.eval();
    return dut.rd;
}
static void put(unsigned addr,unsigned value) {
    dut.sel=dut.wr=1; dut.addr=addr; dut.strb=15; dut.wd=value; edge();
    dut.en=1; edge(); dut.en=dut.wr=dut.sel=0;
}
static void run(unsigned count,bool expect_error=false,unsigned error_status=0x404u) {
#ifdef TN_CHECK_MODEL
    memcpy(ram,mem,sizeof ram);
    tn_model_result result;
    int err=tn_model_run(&model,LIST,count,&result,nullptr,nullptr);
    assert(err>=0 && result.status==(expect_error ? error_status : 2u));
#endif
    put(8,LIST); put(12,count); put(0,1);
    unsigned until=clocks+200000000;
    while (read_reg(4)&1) {
        edge();
        if (clocks==until) { fprintf(stderr,"timeout\n"); exit(1); }
    }
    if (read_reg(4)!=(expect_error?error_status:2u)) {
        fprintf(stderr,"unexpected status %x command %x X=%x W=%x reads=%u writes=%u\n",
                read_reg(4),read_reg(64),read_reg(68),read_reg(80),read_reg(36),read_reg(40)); exit(1);
    }
    assert(!waits);
#ifdef TN_CHECK_MODEL
    assert(read_reg(16)==result.index && read_reg(36)==result.read_words);
    assert(read_reg(40)==result.write_words && !memcmp(mem,ram,sizeof ram));
#endif
}
// One doorbell starts both operators. The second reads the first result
// without a host copy. Repeated writes during fetch must not reset counters.
static void check_mailbox() {
    tn_op_desc d{};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_RELU6;
    d.hin=d.win=d.hout=d.wout=1;
    d.cin=d.cout=4;
    d.x=TN_A; d.y=TN_B;
    d.clip_min=-3; d.clip_max=100;
    memcpy(mem+(LIST-BASE),&d,sizeof d);
    d.x=TN_B; d.y=TN_C;
    d.clip_min=-4; d.clip_max=21;
    memcpy(mem+(LIST-BASE)+64,&d,sizeof d);
    const int8_t input[]={-128,-1,20,127},expected[]={-3,-1,20,21};
    memcpy(mem+(TN_A-BASE),input,4);
    put(8,LIST); put(12,2); put(0,1);
    unsigned until=clocks+1000;
    while (read_reg(4)&1) {
        if (read_reg(16)==1 && !(read_reg(4)&8)) put(0,1);
        else edge();
        assert(clocks<until);
    }
    assert(read_reg(4)==2 && read_reg(16)==1);
    assert(read_reg(36)==2 && read_reg(40)==2);
    assert(read_reg(24)==read_reg(28)+read_reg(32)+2);
    assert(memcmp(mem+(TN_C-BASE),expected,4)==0);
    put(0,2);
    assert(!read_reg(4));
    puts("PASS mailbox: chained DMA, busy doorbell ignored, counts and status");
}
#ifdef TN_YOLO
#include <vector>
#include <string>
static void load_exact(const std::string &path, void *where, size_t bytes) {
    FILE *f=fopen(path.c_str(),"rb");
    if (!f || fread(where,1,bytes,f)!=bytes || fgetc(f)!=EOF) {
        fprintf(stderr,"missing or wrong length: %s (%zu bytes required)\n",path.c_str(),bytes);
        exit(1);
    }
    fclose(f);
}
#ifdef TN_HYBRID
static size_t load_region(const std::string &path, void *where, size_t capacity) {
    FILE *f=fopen(path.c_str(),"rb");
    if (!f) { perror(path.c_str()); exit(1); }
    assert(fseek(f,0,SEEK_END)==0);
    long size=ftell(f);
    assert(size>=0 && (size_t)size<=capacity);
    rewind(f);
    assert(fread(where,1,(size_t)size,f)==(size_t)size);
    assert(fclose(f)==0);
    return (size_t)size;
}

static int hybrid_trace(void *context, const tn_op_desc *desc, const uint8_t *memory) {
    FILE *trace=(FILE *)context;
    size_t bytes=(size_t)desc->hout*desc->wout*align4(desc->cout);
    return fwrite(memory+(desc->y-BASE),1,bytes,trace)==bytes ? TN_OK : TN_FAILED;
}

static int trace_npu_desc(void *context, const uint8_t *ops, unsigned index) {
    tn_op_desc desc;
    memcpy(&desc,ops+index*sizeof desc,sizeof desc);
    return hybrid_trace(context,&desc,mem);
}

static int hybrid_rtl_npu(void *context, uint32_t address, uint32_t count,
                          uint32_t timeout, tn_report *report) {
    (void)timeout; // Simulation timeout is bounded by NPU cycles, not host ticks.
    const uint8_t *ops=mem+(address-BASE);
    put(8,address); put(12,count); put(0,1);
    unsigned n=0,start=clocks;
    while (read_reg(4)&1) {
        for (int i=0;i<16;i++) edge();
        unsigned index=read_reg(16);
        if (index>n) {
            assert(index==n+1);
            if (trace_npu_desc(context,ops,n)!=TN_OK) return TN_FAILED;
            n++;
        }
        if (clocks-start>600000000u) return TN_TIMEOUT;
    }
    if (read_reg(4)!=2 || n+1!=count || read_reg(16)!=count-1) {
        fprintf(stderr,"hybrid NPU segment failed: status=%x index=%u\n",read_reg(4),read_reg(16));
        return TN_FAILED;
    }
    if (trace_npu_desc(context,ops,n)!=TN_OK) return TN_FAILED;
    report->status=read_reg(4); report->index=read_reg(16);
    report->clocks=read_reg(24); report->fetch_clocks=read_reg(28); report->exec_clocks=read_reg(32);
    report->read_words=read_reg(36); report->write_words=read_reg(40); report->clock_hz=read_reg(48);
    assert(report->clocks==report->fetch_clocks+report->exec_clocks+count);
    return TN_OK;
}

static void check_hybrid(const char *path) {
    memset(mem,0xa5,sizeof mem);
    std::string prefix(path);
    uint8_t *plan=mem+(LIST-BASE);
    size_t length=load_region(prefix,plan,TN_YOLO_SCRATCH-TN_LIST);
    tn_hybrid_header header;
    assert(length>=sizeof header);
    memcpy(&header,plan,sizeof header);
    assert(header.total_bytes==length);
    assert(tn_hybrid_validate(mem)==TN_OK);
    load_region(prefix+".params",mem,PARAM_END-BASE);
    if (header.flags&TN_HYBRID_F_PARAMS2)
        load_region(prefix+".params2",mem+(TN_PARAM2-BASE),LIST-TN_PARAM2);
    tn_op_desc first;
    memcpy(&first,plan+sizeof header,sizeof first);
    if (first.cmd==TN_HYBRID_NPU) memcpy(&first,plan+header.desc_offset,sizeof first);
    assert(first.x==TN_A);
    size_t input_bytes=(size_t)first.hin*first.win*align4(first.cin);
    load_exact(prefix+".rgbx",mem+(TN_A-BASE),input_bytes);
    FILE *trace=fopen((prefix+".tensors").c_str(),"wb");
    assert(trace);
    tn_hybrid_backend backend{};
    backend.context=trace;
    backend.run_npu=hybrid_rtl_npu;
    backend.observe=hybrid_trace;
    tn_hybrid_report report{};
    int rc=tn_hybrid_execute(mem,&backend,0x7fffffffu,&report);
    long size=ftell(trace);
    assert(fclose(trace)==0 && size>=0);
    if (rc!=TN_OK || report.stages_completed!=header.stage_count) {
        fprintf(stderr,"hybrid runtime failed: rc=%d stage=%u\n",rc,report.stage_index);
        exit(1);
    }
    FILE *f=fopen((prefix+".sdram").c_str(),"wb");
    assert(f && fwrite(mem,1,sizeof mem,f)==sizeof mem);
    fclose(f);
    f=fopen((prefix+".stats").c_str(),"w");
    assert(f);
    fprintf(f,"%u %u %u %ld %u %u %u %u %u %u\n",report.stages_completed,
            report.npu_commands,report.cpu_stages,size,report.npu.clocks,report.npu.fetch_clocks,
            report.npu.exec_clocks,report.npu.read_words,report.npu.write_words,report.npu.clock_hz);
    fclose(f);
    printf("PASS %s: %u stages, NPU %u commands/CPU %u ops, %ld bytes, %u NPU clocks\n",
           path,report.stages_completed,report.npu_commands,report.cpu_stages,size,report.npu.clocks);
    fflush(stdout);
}
#endif
static void check_route_limits() {
    tn_op_desc d{};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_SILU;
    d.hin=d.win=d.hout=d.wout=8;
    d.cin=d.cout=4;
    d.x=TN_A; d.y=TN_YOLO_SCRATCH;
    memcpy(mem+(LIST-BASE),&d,64);
    for (int i=0;i<256;i++) mem[TN_A-BASE+i]=i;
    run(1);
    for (int i=-128;i<128;i++)
        assert((int8_t)mem[d.y-BASE+(uint8_t)i]==round(i/(1+exp(-i/16.0))));
#ifdef TN_FUSE_SILU
    // Identity OC4 projection exercises the fused path for every signed byte.
    tn_op_desc p=d;
    p.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_PW | TN_F_SILU;
    p.weights=BASE; p.qparams=BASE+16;
    memset(mem,0,16);
    for (unsigned i=0;i<4;i++) {
        mem[5*i]=1;
        tn_qparam q{0,1,0};
        memcpy(mem+16+i*sizeof q,&q,sizeof q);
    }
    memset(mem+(p.y-BASE),0x55,256);
    memcpy(mem+(LIST-BASE),&p,64);
    run(1);
    for (int i=-128;i<128;i++)
        assert((int8_t)mem[p.y-BASE+(uint8_t)i]==round(i/(1+exp(-i/16.0))));
    auto invalid=[](tn_op_desc op) { memcpy(mem+(LIST-BASE),&op,64); run(1,true,0x204u); };
    p.zy=1; invalid(p); p.zy=0;
    p.zm=1; invalid(p); p.zm=0;
#ifndef TN_P6
    p.cmd|=TN_F_RELU6; invalid(p);
    p.cmd^=TN_F_RELU6|TN_F_ADD; invalid(p);
#endif
    p.cmd=d.cmd|TN_F_SILU; invalid(p);
    puts("PASS fused PW+SiLU 256/256 and invalid flag, opcode and zero point");
#endif
    auto reject=[&]() { memcpy(mem+(LIST-BASE),&d,64); run(1,true); };
    d.zx=d.zy=1; reject();
    d.zx=d.zy=0; d.cmd+=TN_SLICE-TN_SILU;
    d.lhs_mul=4; reject();
    d.cmd+=TN_CONCAT-TN_SLICE;
    d.rhs=TN_YOLO_SCRATCH; d.y=TN_B;
    d.hin=d.win=d.hout=d.wout=64;
    d.cout=24; reject(); // rhs is 80 KiB
    d.cout=8; d.rhs=d.y; reject();
    d.rhs=TN_C; d.y=TN_YOLO_SCRATCH;
    d.cout=20; reject(); // output is 80 KiB
    // Keep the SDRAM refresh phase of the pre-existing performance tests stable.
#ifdef TN_SAME_CHECKS
    d={};
    d.cmd=TN_ABI_V1 | (2u<<TN_STEP_SHIFT) | TN_DW;
    d.x=TN_A; d.y=TN_B; d.weights=BASE; d.qparams=BASE+36;
    d.hin=95; d.win=96; d.hout=d.wout=48; d.cin=d.cout=4;
    tn_same_upper3(&d);
    assert(d.top==1 && d.left==0 && d.bottom==1 && d.right==1);
    d.top=0; reject();            // odd height needs top padding
    d.top=1; d.left=2; reject();  // malformed leading byte
    d.left=0; d.right=0; reject();
    d.right=1; d.bottom=0; reject();
    d.bottom=1; d.cmd-=1u<<TN_STEP_SHIFT; d.hout=95; d.wout=96; reject();
    assert(read_reg(36)==0 && read_reg(40)==0);
    puts("PASS rejected illegal asymmetric padding before tensor DMA");
#endif
#ifdef TN_P1_FULL
    const uint32_t header=TN_ABI_V1 | (1u<<TN_STEP_SHIFT);
    d={}; d.x=TN_A; d.y=TN_B; d.hin=d.hout=d.win=d.wout=8; d.cin=d.cout=16;
    d.cmd=header|TN_AVGPOOL;
    d.lhs_mul=0; reject();
    d.lhs_mul=0x0606; reject();
    d.lhs_mul=0x0101; d.top=1; reject();
    d.top=0; d.cmd=header|TN_LUT;
    d.weights=d.qparams=PARAM_END-256;
    d.lhs_mul=16; reject();
    d.lhs_mul=3; reject();
    d.lhs_mul=0; d.weights=d.qparams=PARAM_END-252; reject();
    d.cmd=header|TN_DW5; d.weights=BASE; d.qparams=BASE+400;
    tn_same_upper5(&d); d.left=1; reject();
    d.top=d.left=d.bottom=d.right=0;
    d.cmd=header|TN_MUL; d.rhs=TN_C; d.rhs_mul=3; reject();
    d.rhs_mul=1; d.lhs_shift=32; reject();
    d.lhs_shift=0; d.rhs=TN_B; reject();
    d.rhs=0; d.cmd=header|TN_PW; d.weights=TN_PARAM2; d.qparams=LIST-4; reject();
    assert(read_reg(36)==0 && read_reg(40)==0);
    puts("PASS P1 invalid pool, LUT, DW5, MUL and parameter bank descriptors");
#ifdef TN_WINDOW_FAST
    d={}; d.cmd=header|TN_BILINEAR2; d.x=TN_A; d.y=TN_B;
    d.hin=1; d.win=128; d.hout=2; d.wout=256;
    d.cin=d.cout=64; reject(); // 2048 words in one row
    d.cin=d.cout=4; d.zy=-1; reject();
    d.zy=0; d.bottom=1; reject();
    d.bottom=0; d.lhs_mul=2; reject();
    d.lhs_mul=0; d.hout=1; reject();
    d.hin=d.win=224; d.hout=d.wout=448; d.cin=d.cout=8;
    reject(); // area exceeds 16 bits and the full output exceeds one slot
    d.cmd=header|TN_UP2; reject();
    assert(!read_reg(36) && !read_reg(40));
    puts("PASS P2 invalid row, quantization, padding, reserved fields, shape and full span");
#endif
#endif
#ifdef TN_P2_DENSE
    // The new wide convolution must reject invalid descriptors before
    // touching tensor or weight memory. In particular K=11520 no
    // longer fits in the old 11-bit length field. A large weight span
    // must be checked at full precision.
    d={};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_DENSE3;
    d.x=TN_A; d.y=TN_B; d.weights=BASE; d.qparams=BASE+9*256*4;
    d.hin=d.win=d.hout=d.wout=1;
    d.cin=1284; d.cout=4;
    tn_same_upper3(&d);
    reject();                     // channel limit
    d.cin=146;
    reject();                     // input must be OC4-aligned
    d.cin=1280; d.cout=1280;
    reject();                     // 14.7 MB weight span, exceeds the parameter bank
    d.cin=512; d.cout=8;
    d.weights=PARAM_END-1024; d.qparams=PARAM_END-96;
    reject();                     // otherwise in-range weight and qparam bases
    d.weights=BASE; d.qparams=BASE+9*512*8;
    d.top=0;
    reject();                     // invalid padding at stride 1
    d.top=1;
    d.cmd|=TN_F_RELU6; d.clip_min=7; d.clip_max=3;
    reject();                     // reversed fused clamp bounds
    d.clip_min=0; d.clip_max=96;
#ifndef TN_P6
    d.cmd|=TN_F_SILU;
    memcpy(mem+(LIST-BASE),&d,64);
    run(1,true,0x204u);           // incompatible fused activations
    d.cmd=(TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_DENSE3 | TN_F_ADD);
    d.rhs=TN_C;
    memcpy(mem+(LIST-BASE),&d,64);
    run(1,true,0x204u);           // residual fusion is PW only
#endif
    d.cmd=(TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_DENSE3);
    d.rhs=0;
    d.x=TN_YOLO_SCRATCH;
    d.hin=d.win=d.hout=d.wout=12;
    reject();                     // input occupies 73728 bytes in a 64 KiB slot
    assert(read_reg(36)==0 && read_reg(40)==0);
    puts("PASS P2 invalid DENSE3 channel, weights, shape and fusion descriptors");
#endif
#ifdef TN_P2_SOFTMAX
    d={};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_SOFTMAX;
    d.x=TN_A; d.y=TN_B; d.weights=d.qparams=PARAM_END-1020;
    d.hin=d.win=d.hout=d.wout=1; d.cin=d.cout=10; d.zy=-128;
    reject();  // coefficient table crosses parameter bank
    d.weights=d.qparams=BASE;
    d.cout=12; reject();
    d.cout=10; d.zy=0; reject();
    d.zy=-128; d.hin=d.hout=2; reject();
    d.hin=d.hout=1; d.lhs_shift=1; reject();
    assert(read_reg(36)==0 && read_reg(40)==0);
    puts("PASS P2 invalid Softmax shape, table and output quantization");
#endif
    run(1025,true,0x104u);
    puts("PASS SiLU 256/256 and invalid slice, concat, quantization, slot and list bounds");
}
#ifdef TN_CHECK_MODEL
static int collect_tensor(void *ctx,uint32_t index,const tn_op_desc *,const int8_t *data,size_t n) {
    auto &gold=*static_cast<std::vector<std::vector<uint8_t>> *>(ctx);
    assert(index==gold.size());
    gold.emplace_back(data,data+n);
    return 0;
}

static void check_model_errors() {
    tn_op_desc d{};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_FC;
    d.hin=d.win=d.hout=d.wout=1;
    d.cin=4; d.cout=5; d.x=TN_A; d.y=TN_B;
    d.weights=BASE; d.qparams=BASE+32;
    memset(mem,0,128);
    memset(mem+(TN_B-BASE),0x77,8);
    memcpy(mem+(LIST-BASE),&d,64);
    mem[127]=1;  // bad shift in the last physical lane, after a valid OC4
    run(1,true);
    mem[127]=0;
    mem[7+32]=0x80;  // first multiplier has bit 31 set
    run(1,true);
    mem[7+32]=0;
    d.x++;
    memcpy(mem+(LIST-BASE)+64,&d,64);
    run(2,true,0x304);
    d.cmd|=0x800;
    memcpy(mem+(LIST-BASE)+64,&d,64);
    run(2,true,0x204);
#ifdef TN_P0_TILE
    // With tile-first DENSE3, a bad second OC4 leaves only the first
    // 12 pixels of OC4 #0 in memory. Test both sides of the 2044-word split.
    d={};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_DENSE3;
    d.hin=d.hout=3; d.win=d.wout=7; d.cin=256; d.cout=8;
    d.x=TN_A; d.y=TN_B; d.weights=BASE; d.qparams=BASE+9*256*8;
    memset(mem,0,9*256*8+96);
    memset(mem+(TN_B-BASE),0x77,3*7*8);
    d.top=d.bottom=d.left=d.right=1;
    mem[9*256*8+95]=1;
    memcpy(mem+(LIST-BASE),&d,64);
    run(1,true);
    assert(read_reg(40)==12);
#ifdef TN_DENSE_ROWS
    // 56 windows per bank x 4 banks = 7 output rows, so the failed
    // first tile must read exactly 8 input lines, not the entire image.
    d.hin=d.hout=d.win=d.wout=32; d.cin=16;
    d.qparams=BASE+9*16*8;
    mem[9*16*8+95]=1;
    memcpy(mem+(LIST-BASE),&d,64);
    run(1,true);
    assert(read_reg(40)==224 && read_reg(36)==8*128+2*(144+12));
#endif
#endif
#ifdef TN_MEM_BL4
    // PW prefetch may fetch OC4 #1 while #0 runs. Invalid Q for #1
    // must stop the producer before the third group and drain ten stores.
    d={};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_PW;
    d.hin=d.hout=2; d.win=d.wout=5; d.cin=64; d.cout=12;
    d.x=TN_A; d.y=TN_B; d.weights=BASE; d.qparams=BASE+64*12;
    memset(mem,0,64*12+144);
    mem[64*12+95]=1;
    memset(mem+(TN_B-BASE),0x77,10*12);
    memcpy(mem+(LIST-BASE),&d,64);
    run(1,true);
    assert(read_reg(40)==10 && read_reg(36)==160+2*(64+12));
#endif
#ifdef TN_P5
    auto invalid_p5=[&](tn_op_desc op, unsigned status=0x404) {
        memcpy(mem+(LIST-BASE),&op,64);
        run(1,true,status);
        assert(read_reg(36)==0 && read_reg(40)==0);
    };
    d={};
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_EW;
    d.hin=d.hout=32; d.win=d.wout=33; d.cin=d.cout=64;
    d.x=TN_A; d.y=TN_B; d.rhs=TN_C;
    d.top=5; invalid_p5(d);
    d.top=64; invalid_p5(d);
    d.top=TN_EW_MIN; invalid_p5(d); // needs unit multiplier
    d.lhs_mul=1; d.zr=1; invalid_p5(d);
    d.top=TN_EW_MUL; d.rhs_mul=1; invalid_p5(d);
    d.rhs_mul=0; d.top=0; d.rhs=TN_YOLO_SCRATCH; invalid_p5(d);
    d.top=TN_EW_BCAST_C; d.rhs=TN_B; invalid_p5(d);
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_PW | TN_F_VIEW;
    d.weights=BASE; d.qparams=BASE+4096; d.top=0;
    d.x=TN_A+4; d.y=TN_B+4;
    d.lhs_mul=64; d.lhs_shift=68; invalid_p5(d); // input offset overrun
    d.lhs_mul=68; d.lhs_shift=64; invalid_p5(d);
    d.lhs_shift=1280; invalid_p5(d); // parent span exceeds 1.25 MiB
    d.lhs_shift=72; d.y=TN_A+8; invalid_p5(d); // alias by slot
    d.y=TN_B; d.rhs_shift=1; invalid_p5(d);
    d.rhs_shift=0; d.cmd|=TN_F_ADD; invalid_p5(d,0x204);
    d.cmd=TN_ABI_V1 | (1u<<TN_STEP_SHIFT) | TN_DENSE3 | TN_F_VIEW;
    d.top=d.bottom=d.left=d.right=1; invalid_p5(d); // DENSE3 cannot gather X
    d={};
    d.cmd=TN_ABI_V1 | TN_DENSE3;
    d.hin=d.win=16; d.cin=d.cout=8;
    d.x=TN_A; d.y=TN_B; d.weights=BASE; d.qparams=BASE+2048;
    assert(!tn_window_config(&d,3,5,1,2,2,1));
    assert(d.hout==12 && d.wout==6 && d.reserved==0x524);
    assert(tn_model_check(TN_MODEL_P5,&d)==TN_MODEL_HEADER);
#ifdef TN_P6
    auto bad=d;
    bad.cmd+=TN_PW-TN_DENSE3; invalid_p5(bad,0x204);
    bad=d; bad.reserved|=1<<11; invalid_p5(bad);
    bad=d; bad.hout++; invalid_p5(bad);
    bad=d; bad.top=5; bad.hout+=5; invalid_p5(bad);
    bad=d; bad.left=8; invalid_p5(bad);
    bad=d; bad.cin=256; bad.reserved=7; bad.hout=16; bad.wout=9; invalid_p5(bad); // K=2048
    bad=d; bad.weights=TN_A-64; invalid_p5(bad);
    bad=d; bad.cmd|=TN_F_SILU|TN_F_ADD; bad.zy=1; invalid_p5(bad,0x204);
    bad=d; bad.cmd|=TN_F_ADD; bad.rhs=TN_B; invalid_p5(bad);
    bad=d; bad.cmd|=TN_F_RELU6; bad.clip_min=2; invalid_p5(bad);
    bad=d; bad.cmd+=TN_DW-TN_DENSE3; bad.reserved=8;
    bad.hout=16; bad.wout=8; invalid_p5(bad); // DW width > 8
    bad.reserved=0x440; bad.hout=8; bad.win=bad.wout=115; invalid_p5(bad);
    puts("PASS P6 window and fusion rejection before DMA");
#else
    invalid_p5(d,0x204);
#endif
#endif
    puts("PASS C/RTL errors: status, index, partial writes, DMA word counts");
}
#endif
static void check(const char *path) {
    tn_op_desc ops[MAX_OPS];
    unsigned count=load(path,ops);
    memset(ram,0xa5,sizeof ram);
    const std::string prefix(path);
    std::vector<std::vector<uint8_t>> gold;
    size_t total=0;
#ifdef TN_CHECK_MODEL
    size_t bank1=0,bank2=0;
    for (unsigned i=0;i<count;++i) {
        tn_model_sizes sizes;
        auto &d=ops[i];
        int err=tn_model_layout(model.profile,&d,&sizes);
        if (err) { fprintf(stderr,"%s #%u rejected by C model: %d\n",path,i,err); exit(1); }
        if (sizes.weights) {
            uint32_t end=d.weights+sizes.weights;
            if (sizes.qparams && d.qparams+sizes.qparams>end) end=d.qparams+sizes.qparams;
            if (d.weights>=TN_PARAM2) bank2=std::max(bank2,size_t(end-TN_PARAM2));
            else bank1=std::max(bank1,size_t(end-BASE));
        }
        if (i==0) {
            load_exact(prefix+".rgbx",tensor(tn_tensor_base(&d,d.x),sizes.x),sizes.x);
            if (sizes.rhs && d.rhs!=d.x)
                load_exact(prefix+".rhs",tensor(d.rhs,sizes.rhs),sizes.rhs);
            // Two-input LUT -> ADD subtraction reference. The second
            // external input is consumed only by the ADD, never by LUT.
            if ((d.cmd&255)==TN_LUT && count==2 && (ops[1].cmd&255)==TN_ADD &&
                d.rhs==TN_C && ops[1].x==TN_C)
                load_exact(prefix+".rhs",tensor(TN_C,sizes.x),sizes.x);
        }
    }
    load_exact(prefix+".params",ram,bank1);
    if (bank2) load_exact(prefix+".params2",ram+(TN_PARAM2-BASE),bank2);
    memcpy(ram+(LIST-BASE),ops,count*64);
    memcpy(mem,ram,sizeof ram);
    tn_model_result result;
    int err=tn_model_run(&model,LIST,count,&result,collect_tensor,&gold);
    if (err) { fprintf(stderr,"%s #%u model error %d\n",path,result.index,err); exit(1); }
    for (const auto &v:gold) total+=v.size();
#else
    rng=12345;
    unsigned len=ops[0].hin*ops[0].win*align4(ops[0].cin);
    int8_t *image=tensor(ops[0].x,len);
    use_packed=getenv("TN_PACKED") && !strcmp(getenv("TN_PACKED"),"1");
    if (use_packed) {
        size_t bytes=0, extra=0;
        for (unsigned i=0;i<count;i++) if (ops[i].weights) {
            if (ops[i].weights>=TN_PARAM2) {
                assert(ops[i].weights==TN_PARAM2+extra && ops[i].qparams>=ops[i].weights);
                extra=ops[i].qparams-TN_PARAM2+12*align4(ops[i].cout);
                assert(extra<=LIST-TN_PARAM2);
                continue;
            }
            assert(ops[i].weights==BASE+bytes && ops[i].qparams>=ops[i].weights);
            bytes=(size_t)ops[i].qparams-BASE+
                  ((ops[i].cmd&255)==TN_SOFTMAX ? 1024 :
                   (ops[i].cmd&255)==TN_LUT ? (ops[i].lhs_mul?4096:256) : 12*align4(ops[i].cout));
            assert(bytes<=PARAM_END-BASE);
        }
        load_exact(prefix+".params",ram,bytes);
        if (extra) load_exact(prefix+".params2",ram+(TN_PARAM2-BASE),extra);
        load_exact(prefix+".rgbx",image,len);
#ifdef TN_P1_FULL
        if (count==1 && ops[0].rhs==TN_C && ops[0].x==TN_A) {
            const auto &op=ops[0];
            size_t n=((op.cmd&255)==TN_MUL && op.rhs_mul==TN_CHANNEL)?op.cin:len;
            load_exact(prefix+".rhs",tensor(TN_C,n),n);
        }
#endif
    } else {
        for(unsigned i=0;i<len;i++) image[i]=(int)(random_word()>>24)-128;
    }
    memcpy(mem,ram,sizeof ram);
    for (unsigned i=0;i<count;i++) {
        size_t bytes;
        int8_t *out=execute(&ops[i],0,&bytes);
        gold.emplace_back(out,out+bytes);
        total+=bytes;
    }
    memcpy(mem,ram,PARAM_END-BASE);
    memcpy(mem+(LIST-BASE),ops,count*64);
#endif
    // Optional ordered RTL outputs, including OC4 tail bytes, for model-level audits.
    FILE *trace=nullptr;
    if (getenv("TN_DUMP_TENSORS") && !strcmp(getenv("TN_DUMP_TENSORS"),"1")) {
        trace=fopen((prefix+".tensors").c_str(),"wb");
        assert(trace);
    }
    auto compare=[&](unsigned i) {
        auto &v=gold[i];
        auto a=mem+(tn_tensor_base(&ops[i],ops[i].y)-BASE);
        if (trace && fwrite(a,1,v.size(),trace)!=v.size()) abort();
        if (memcmp(a,v.data(),v.size())) for(size_t j=0;j<v.size();j++) {
            if (a[j]==v[j]) continue;
            fprintf(stderr,"FAIL %s #%u op=%08x at %zu actual=%d expected=%d\n",
                    path,i,ops[i].cmd,j,(int8_t)a[j],(int8_t)v[j]);
            exit(1);
        }
    };
    // One doorbell per graph. A fresh 16-word descriptor fetch gives us
    // at least 32 clocks to sample each tensor before its slot is reused.
    put(8,LIST); put(12,count); put(0,1);
    unsigned n=0, start=clocks;
    while (read_reg(4)&1) {
        for (int i=0;i<16;i++) edge();
        if (read_reg(16)>n) compare(n++);
        if (clocks-start>600000000u) { fprintf(stderr,"timeout at %u\n",n); exit(1); }
    }
    if (read_reg(4)!=2 || n+1!=count) {
        fprintf(stderr,"status=%x index=%u cmd=%x\n",read_reg(4),n,ops[n].cmd);
        exit(1);
    }
    compare(n);
    if (trace && fclose(trace)) abort();
#ifdef TN_P5
    // A view trace includes the untouched channels of its parent.
    size_t written=0;
    for (unsigned i=0;i<count;i++) written+=size_t(ops[i].hout)*ops[i].wout*align4(ops[i].cout);
    assert(read_reg(40)*4==written);
#else
    assert(read_reg(40)*4==total);
#endif
#ifdef TN_CHECK_MODEL
    if (result.read_words!=read_reg(36) || result.write_words!=read_reg(40)) {
        fprintf(stderr,"%s DMA mismatch: C R%u W%u, RTL R%u W%u\n",path,
                result.read_words,result.write_words,read_reg(36),read_reg(40));
        exit(1);
    }
    assert(read_reg(16)==result.index && read_reg(4)==result.status);
    assert(!memcmp(ram,mem,sizeof ram));
#endif
    if (!getenv("TN_DUMP_SDRAM") || strcmp(getenv("TN_DUMP_SDRAM"),"0")) {
        FILE *image_file=fopen((prefix+".sdram").c_str(),"wb");
        assert(image_file && fwrite(mem,1,sizeof mem,image_file)==sizeof mem);
        fclose(image_file);
    }
    FILE *f=fopen((prefix+".stats").c_str(),"w");
    assert(f);
    fprintf(f,"%u %zu %u %u %u\n",count,total,read_reg(24),read_reg(36),read_reg(40));
    fclose(f);
    printf("PASS %s: %u tensors, %zu bytes, %u clocks, R %u W %u\n",
           path,count,total,read_reg(24),read_reg(36),read_reg(40));
    fflush(stdout);
}
#else
static void check(const char *path) {
    tn_op_desc ops[MAX_OPS];
    unsigned count=load(path,ops);
    memset(ram,0xa5,sizeof ram);
    rng=12345;
    unsigned len=ops[0].hin*ops[0].win*align4(ops[0].cin);
    int8_t *image=tensor(ops[0].x,len);
    for(unsigned i=0;i<len;i++) image[i]=(int)(random_word()>>24)-128;
    memcpy(mem,ram,sizeof ram);
    uint64_t total=0,cycles=0,reads=0,writes=0;
    for (unsigned i=0;i<count;i++) {
        const tn_op_desc &d=ops[i];
        size_t bytes;
        int8_t *out=execute(&d,0,&bytes);
        if (d.weights) {
            unsigned start=d.weights-BASE;
            unsigned end=d.qparams-BASE+12*align4(d.cout);
            memcpy(mem+start,ram+start,end-start);
        }
        memcpy(mem+(LIST-BASE),&d,64);
        memset(mem+(d.y-BASE),0x55,bytes);
        run(1);
        cycles+=read_reg(24); reads+=read_reg(36); writes+=read_reg(40);
        if (memcmp(mem+(d.y-BASE),out,bytes)) {
            for(unsigned j=0;j<bytes;j++) if (mem[d.y-BASE+j]!=(uint8_t)out[j]) {
                fprintf(stderr,"FAIL %s #%u op=%08x at %u actual=%d expected=%d\n",
                        path,i,d.cmd,j,(int8_t)mem[d.y-BASE+j],out[j]);
                exit(1);
            }
        }
        total+=bytes;
    }
    printf("PASS %s: %u ops, %llu bytes, %llu clocks, R %llu W %llu\n",path,count,
        (unsigned long long)total,(unsigned long long)cycles,
        (unsigned long long)reads,(unsigned long long)writes);
    fflush(stdout);
    // Check illegal in-place output and malformed activation addresses.
    ops[0].y=ops[0].x; memcpy(mem+(LIST-BASE),ops,64); run(1,true);
    ops[0].y=LIST; memcpy(mem+(LIST-BASE),ops,64); run(1,true);
}
#endif
int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    dut.rst_n=0; edge(); edge(); dut.rst_n=1; edge();
#ifdef TN_STREAM
    for(int i=0;i<11000;i++) edge();
#endif
    assert(read_reg(44)==0x544e0101u);
    check_mailbox();
#ifdef TN_YOLO
    check_route_limits();
#endif
    for(int i=1;i<argc;i++) {
#ifdef TN_HYBRID
        check_hybrid(argv[i]);
#else
        check(argv[i]);
#endif
    }
#ifdef TN_CHECK_MODEL
    check_model_errors();
#endif
    dut.final();
    return 0;
}
