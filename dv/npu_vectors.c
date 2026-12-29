// Generate RV32 test fixtures and per-node FNV-1a fingerprints from the
// explicit scalar reference. The FPGA receives only commands, seeds and
// check values, never the full expected activation tensors.
#define TN_REFERENCE_LIB
#include "../evaluation/npu/operators/reference.c"

static void generate(const char *path,const char *name) {
    tn_op_desc cmd[MAX_OPS];
    unsigned n=load(path,cmd);
    printf("static const uint32_t %s[%u][16] = {\n",name,n);
    for(unsigned j=0;j<n;j++) {
        uint32_t raw[16];
        memcpy(raw,cmd+j,sizeof raw);
        printf("{");
        for(unsigned k=0;k<16;k++) printf("0x%08xu,",raw[k]);
        printf("},\n");
    }
    printf("};\nstatic const uint32_t %s_expected[%u] = {\n",name,n);
    rng=12345;
    memset(ram,0xa5,sizeof ram);
    unsigned len=cmd[0].hin*cmd[0].win*align4(cmd[0].cin);
    int8_t *image=tensor(cmd[0].x,len);
    for(unsigned i=0;i<len;i++) image[i]=(int)(random_word()>>24)-128;
    size_t bytes=0;
    int8_t *out=NULL;
    for(unsigned j=0;j<n;j++) {
        out=execute(cmd+j,0,&bytes);
        uint32_t h=2166136261u;
        for(size_t i=0;i<bytes;i++) h=(h^(uint8_t)out[i])*16777619u;
        printf("0x%08xu,\n",h);
    }
    printf("};\nstatic const int8_t %s_logits[%zu] = {",name,bytes);
    for(size_t i=0;i<bytes;i++) printf("%d,",out[i]);
    printf("};\n");
}
int main(int argc,char **argv) {
    assert(argc==4);
    generate(argv[1],"fused");
    generate(argv[2],"unfused");
    generate(argv[3],"full");
    return 0;
}
