// Standalone tn_softmax area trial only. This is not the SoC's BL4 bus model.
#include "Vtn_softmax.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

static uint32_t mem[1<<21], lut[256];
constexpr unsigned X=0xe4000, Y=0x134000;
static Vtn_softmax dut;
static void tick() {
    dut.clk=0; dut.eval();
    auto next=lut[dut.table_addr];
    if (dut.table_we) lut[dut.table_addr]=dut.rdata;
    dut.clk=1; dut.eval();
    dut.table_q=next;
}
static void setup(unsigned op,int rows,int channels) {
    for(int i=0;i<16;i++) dut.d[i]=0;
    dut.d[1]=0x30000000+4*X;
    dut.d[3]=0x30000000+4*Y;
    dut.d[4]=dut.d[5]=0x30000000;
    dut.d[6]=dut.d[8]=1+(rows<<16);
    dut.d[7]=channels+(channels<<16);
    dut.d[15]=op;
}
static bool run(int writes) {
    dut.active=0; dut.ready=0; dut.ack=0;
    dut.start=1; tick(); dut.start=0; dut.active=1;
    bool pending=false;
    uint32_t word=0;
    for(unsigned t=0;t<10000000;t++) {
        dut.ack=pending; dut.rdata=word;
        dut.ready=t%5!=0;
        dut.clk=0; dut.eval();
        if(dut.done) { assert(!pending && writes==0); return true; }
        if(dut.move_fault) { assert(!dut.req); return false; }
        pending=dut.ready && dut.req;
        if(pending) {
            assert(!dut.ack);
            word=mem[dut.addr];
            if(dut.wr) { mem[dut.addr]=dut.data; --writes; }
        }
        tick();
    }
    throw std::runtime_error("timeout");
}

static void load(const std::string& name,void *dst,int n) {
    std::ifstream f(name,std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(dst),n) || f.peek()!=EOF)
        throw std::runtime_error(name);
}
static void moves() {
    for(int i=0;i<15;i++) mem[X+5+i]=i+17;
    // Transpose a 3 x 5 matrix, including a negative end-of-row delta.
    setup(0x5357,3,20);
    dut.d[2]=5+(7<<16);
    dut.d[13]=1+(uint32_t(uint16_t(1-4*3))<<16);
    dut.d[14]=1+(3<<16);
    assert(run(15));
    for(int i=0;i<15;i++) assert(mem[Y+7+i]==mem[X+5+(i%3)*5+i/3]);
    // Four phases interleaved into a doubled spatial grid.
    setup(0x5357,3,20);
    dut.d[13]=1+(12<<16);
    dut.d[14]=1+(2<<16);
    for(int p=0;p<4;p++) {
        dut.d[2]=5+(((p/2)*10+(p%2))<<16);
        dut.d[10]=p==3?2:0;
        assert(run(15));
    }
    for(int i=0;i<60;i++) {
        int y=i/10,x=i%10;
        assert(mem[Y+i]==((y%2 && x%2)?0:mem[X+5+y/2*5+x/2]));
    }
    setup(0x5357,1,8);
    dut.d[14]=0x1ffff;
    assert(!run(1)); // Reject an address below the first tensor window.
    std::cout<<"PASS transpose, phase writes, fill and guard\n";
}
int main(int argc,char**argv) {
    assert(argc==2);
    dut.rst_n=0; tick(); dut.rst_n=1;
    moves();
    std::string path=std::string(argv[1])+"/";
    load(path+"table.bin",mem,1024);
    std::ifstream meta(path+"meta.txt");
    uint32_t expected[80000];
    int model,bits,even,count=0;
    while(meta>>model>>bits>>even) {
        std::string prefix=path+std::to_string(model);
        load(prefix+".in",mem+X,320000);
        load(prefix+".ref",expected,320000);
        assert(bits==8 || bits==9 || bits==11);
        for(unsigned offset=0;offset<80000;offset+=20000) {
            setup(bits==8?0x5351:bits==9?0x5353:0x5355,200,400);
            dut.d[1]+=4*offset; dut.d[3]+=4*offset;
            dut.d[2]=even<<24;
            assert(run(20000));
        }
        unsigned diffs=0, max_error=0, fixed_errors=0;
        auto a=reinterpret_cast<const uint8_t*>(mem+Y);
        auto b=reinterpret_cast<const uint8_t*>(expected);
        auto x=reinterpret_cast<const int8_t*>(mem+X);
        for(int base=0;base<320000;base+=400) {
            int maximum = *std::max_element(x+base,x+base+400);
            uint64_t total=0;
            for(int i=base;i<base+400;i++) total+=mem[maximum-x[i]];
            for(int i=base;i<base+400;i++) {
                uint64_t numerator=uint64_t(mem[maximum-x[i]])<<bits;
                unsigned q=numerator/total;
                uint64_t twice_rem=2*(numerator%total);
                if(twice_rem>total || (twice_rem==total && (!even || (q&1)))) q++;
                fixed_errors+=a[i]!=std::min(q,127u);
                diffs+=a[i]!=b[i];
                max_error=std::max(max_error,unsigned(std::abs(int(a[i])-int(b[i]))));
            }
        }
        std::cout<<"model="<<model<<" bits="<<bits<<" even="<<even<<" q22_diffs="<<fixed_errors
                 <<" fp_diffs="<<diffs<<" max_lsb="<<max_error<<std::endl;
        assert(fixed_errors==0 && max_error<=1);
        count++;
    }
    assert(count==8);
    std::cout<<"PASS RTL vs integer Q22 on 2560000 output codes\n";
}
