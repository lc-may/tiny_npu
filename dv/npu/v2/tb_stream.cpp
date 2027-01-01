// BL4 pin-level memory and APB accesses are shared with the v1 regression.
#include "../testbench.hpp"
#include "tn2_model.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Tensor {
    uint32_t offset;
    std::vector<int8_t> bytes;
};

static int snapshot(void *ctx, uint32_t index, const tn_op_desc *desc, const int8_t *data, size_t n) {
    auto &trace=*static_cast<std::vector<Tensor> *>(ctx);
    assert(index==trace.size());
    trace.push_back({tn_tensor_base(desc, desc->y)-TN_MODEL_BASE, {data,data+n}});
    return 0;
}

static void verify(const std::string &name) {
    std::ifstream spec(name+".case");
    uint32_t words, status, index, reads, writes, nparts, nheads;
    assert(spec >> words >> status >> index >> reads >> writes >> nparts >> nheads);
    memset(ram,0xa5,sizeof ram);
    for (uint32_t i=0;i<nparts;i++) {
        uint32_t off,n;
        std::string path;
        assert(spec >> off >> n >> path);
        assert(n<=sizeof ram && off<=sizeof ram-n);
        std::ifstream file(path,std::ios::binary);
        assert(file.read(reinterpret_cast<char *>(ram)+off,n) && file.peek()==EOF);
    }
    memcpy(mem,ram,sizeof ram);
    tn_model_result result;
    std::vector<Tensor> trace;
    int err=tn2_model_run(&model,LIST,words,&result,snapshot,&trace);
    if (err<0 || result.status!=status || result.index!=index ||
        (reads!=UINT32_MAX && result.read_words!=reads) || (writes!=UINT32_MAX && result.write_words!=writes)) {
        std::cerr<<name<<" C model status/index/R/W: "<<result.status<<"/"<<result.index
                 <<"/"<<result.read_words<<"/"<<result.write_words<<"\n";
        exit(1);
    }
    // Compare the final C result with an independent fixture before running RTL.
    if (nheads) {
        std::ifstream expected(name+".gold",std::ios::binary);
        for (uint32_t i=0;i<nheads;i++) {
            uint32_t off,n;
            assert(spec >> off >> n);
            assert(n<=sizeof ram && off<=sizeof ram-n);
            std::vector<char> bytes(n);
            assert(expected.read(bytes.data(),n));
            assert(!memcmp(bytes.data(),ram+off,n));
        }
        assert(expected.peek()==EOF);
    }

    put(8,LIST); put(12,words); put(0,1);
    reads=result.read_words; writes=result.write_words;
    const unsigned start=clocks;
    uint32_t retired=0;
    size_t checked=0;
#ifdef TN_DOT_PROFILE
    std::ofstream profile(name+".profile");
    uint32_t previous=0, dots=0, ahead=0, groups=0;
#endif
    while (read_reg(4)&1) {
        // Sample while busy. The index returns to the last valid launch on END.
        uint32_t active=read_reg(16);
        if (active!=retired) {
            assert(active==retired+1 && retired<trace.size());
            const auto &t=trace[retired++];
            if (memcmp(mem+t.offset,t.bytes.data(),t.bytes.size())) {
                std::cerr<<name<<": tensor mismatch at launch "<<retired-1<<"\n";
                exit(1);
            }
            checked+=t.bytes.size();
#ifdef TN_DOT_PROFILE
            const uint32_t elapsed=read_reg(24);
            profile<<elapsed-previous<<" "<<dut.dot_cycles-dots<<" "
                   <<dut.ahead_cycles-ahead<<" "<<dut.captures-groups<<"\n";
            previous=elapsed;
            dots=dut.dot_cycles; ahead=dut.ahead_cycles; groups=dut.captures;
#endif
        }
        edge();
        assert(clocks-start<600000000u);
    }
    if (read_reg(4)!=status || read_reg(16)!=index || read_reg(36)!=reads ||
        read_reg(40)!=writes || retired!=trace.size()) {
        std::cerr<<name<<" DV status/index/R/W/retired/pc: "<<read_reg(4)<<"/"<<read_reg(16)
                 <<"/"<<read_reg(36)<<"/"<<read_reg(40)<<"/"<<retired<<"/"<<read_reg(20)<<"\n";
        exit(1);
    }
    assert(!memcmp(mem,ram,sizeof ram));
#ifdef TN_DOT_PROFILE
    profile<<read_reg(24)-previous<<" 0 0 0\n";  // END or error suffix
    profile.close();
    assert(profile.good());
#endif
    if (!err) {
        assert(read_reg(20)==words);
        assert(read_reg(24)==read_reg(28)+read_reg(32)+retired);
    }
    std::ofstream stats(name+".dv");
    stats<<result.status<<" "<<result.index<<" "<<reads<<" "<<writes<<" "<<checked
         <<" "<<read_reg(24)<<" "<<read_reg(28)<<" "<<read_reg(32)<<"\n";
    assert(stats.good());
    std::cout<<"PASS C+DV "<<name<<" words="<<words<<" launches="<<retired
             <<" bytes="<<checked<<" cycles="<<read_reg(24)<<std::endl;
}

int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    dut.rst_n=0; edge(); edge(); dut.rst_n=1; edge();
    for (int i=0;i<11000;i++) edge();
    assert(read_reg(44)==0x544e0200u);
    assert(argc>1);
    for (int i=1;i<argc;i++) verify(argv[i]);
    dut.final();
}
