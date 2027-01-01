#include "Vtb_no_xip.h"
#include "verilated.h"
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static Vtb_no_xip soc;
static unsigned clocks,phase,expected,xip_accesses,npu_reads,bits,rx_at;
static uint8_t byte;
static bool store,armed;
static std::deque<uint8_t> received;
static const unsigned bit_cycles=234;
static void check(bool ok,const char *msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << " at CPU clock " << clocks << " addr 0x" << std::hex << soc.addr << "\n";
        exit(1);
    }
}
static void cycle() {
    // Sample bus on the CPU falling edge, then complete the CPU period.
    do {
        soc.clk=1; soc.eval();
        soc.clk=0; soc.eval();
    } while(soc.cpu_clk);
    ++clocks;
    if(!soc.reset_n) {
        rx_at=0;
        return;
    } else {
        if (phase) {
            check(soc.err && soc.ready==(phase==2),"incorrect AHB ERROR duration");
            phase = phase==1 ? 2 : 0;
        } else check(!soc.err,"unexpected AHB fault");
        if (soc.transfer && soc.ready) {
            if (soc.addr>=0x10000000u && soc.addr<0x10400000u) {
                check(armed,"unexpected ROM XIP access");
                if(!xip_accesses) check(soc.addr==expected && soc.wr==store,"wrong fault address or direction");
                check(!soc.selected,"XIP address unexpectedly mapped");
                ++xip_accesses;
                phase=1;
            }
            if(soc.addr==0x4000502cu && !soc.wr) ++npu_reads;
        }
    }
    if (!rx_at) {
        if (!soc.tx) {rx_at=clocks+bit_cycles*3/2; bits=0; byte=0;}
    } else if(clocks==rx_at) {
        if(bits<8) {
            byte|=soc.tx<<bits++;
            rx_at+=bit_cycles;
        } else {
            check(soc.tx,"UART stop bit");
            received.push_back(byte);
            rx_at=0;
        }
    }
}
static void wait(unsigned n) {
    while(n--) cycle();
}
static void send(uint8_t b) {
    soc.rx=0;wait(bit_cycles);
    for(int i=0;i<8;++i){soc.rx=(b>>i)&1;wait(bit_cycles);}
    soc.rx=1;wait(bit_cycles);
}
static void expect(const std::string &wanted) {
    for(unsigned char v:wanted) {
        unsigned until=clocks+60000;
        while(received.empty() && clocks<until) cycle();
        check(!received.empty(),"UART reply timeout");
        if(received.front()!=v)
            std::cerr<<"expected "<<(int)v<<" got "<<(int)received.front()<<"\n";
        check(received.front()==v,"wrong UART byte");
        received.pop_front();
    }
}
static void probe(int kind,unsigned address,bool s2) {
    armed=false; phase=0; xip_accesses=0; npu_reads=0; rx_at=0; received.clear();
    expected=address; store=kind==1;
    soc.rx=1; soc.rst=1; soc.s2=s2; wait(50); soc.rst=0;
    expect("BOOT\r\n");
    std::ifstream f("probe"+std::to_string(kind)+".frame",std::ios::binary);
    std::vector<uint8_t> frame{std::istreambuf_iterator<char>(f),{}};
    check(frame.size()>20,"missing probe frame");
    if (!kind) {
        for(unsigned i=0;i<16;++i) send(i==7 ? 0x10 : frame[i]);
        expect("E2");
        for(unsigned i=0;i<16;++i) send(frame[i]);
        expect("A");
        for(unsigned i=16;i<frame.size();++i) send(frame[i]^(i+1==frame.size()));
        expect("C");
        check(!xip_accesses && !npu_reads,"bad frame executed");
    }
    for(unsigned i=0;i<16;++i) send(frame[i]);
    expect("A");
    for(unsigned i=16;i<frame.size();++i) send(frame[i]);
    expect("K"); armed=true;
    expect("R!");
    check(xip_accesses>=1 && phase==0 && npu_reads==1,"missing NPU read or XIP bus fault");
    std::cout<<"PASS S2="<<s2<<" uart=BOOT,AK,R,! XIP kind="<<kind
             <<" address=0x"<<std::hex<<address<<std::dec<<" faults="<<xip_accesses
             <<" NPU ABI reads="<<npu_reads<<std::endl;
}
int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    probe(0,0x10000000u,false);
    probe(1,0x103ffffcu,true);
    probe(2,0x10000100u,false);
    std::cout<<"PASS invalid target E2, CRC failure C, 3 UART boots and default ERROR, cycles="<<clocks<<"\n";
    soc.final();
}
