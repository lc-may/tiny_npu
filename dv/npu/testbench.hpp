#pragma once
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
#include "../../evaluation/npu/operators/reference.c"
#ifdef TN_CHECK_MODEL
#include <algorithm>
#include "tn_model.h"
static const tn_model model{reinterpret_cast<uint8_t *>(ram), sizeof ram};
#endif
#ifdef TN_HYBRID
#include "tiny_npu_hybrid.h"
#endif
static Vapb_tiny_npu dut;
static uint8_t mem[sizeof ram];
static unsigned clocks,waits;
static uint32_t read_data;
static bool writable(unsigned off) {
    if (off>=TN_YOLO_SCRATCH-BASE && off<sizeof mem) return true;
    return off>=PARAM_END-BASE && off<LIST-BASE;
}

static void edge() {
    ++clocks;
    dut.clk=0;
#ifdef TN_STREAM
    static int row=-1,pending=-1;
    static unsigned last_ref;
    dut.eval();
    int off=-1;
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
    if (last_ref) assert(clocks-last_ref<450);
    dut.dq_en=(pending>=0);
    if (dut.dq_en) memcpy(&read_data,mem+pending,4);
    dut.dq_in=read_data;
    // This edge already sampled DQ. Present the next word for the next
    // falling edge (two SDRAM edges from the corresponding command).
    pending=off;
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
