/* Scalar baseline on host. Never copy golden outputs to the device. */
#define TN_REFERENCE_LIB
#define TN_YOLO
#include "../operators/reference.c"
static void read_file(const char *name, void *dest, size_t size) {
    FILE *f=fopen(name,"rb");
    assert(f && fread(dest,1,size,f)==size && fgetc(f)==EOF);
    fclose(f);
}
int main(int argc, char **argv) {
    assert(argc>=9);
    tn_op_desc ops[MAX_OPS];
    unsigned count=load(argv[1],ops);
    use_packed=1;
    size_t end=0;
    for (unsigned i=0;i<count;i++) {
        assert(ops[i].y!=TN_A);
        if (ops[i].weights) {
            assert(ops[i].weights==BASE+end);
            end=ops[i].qparams-BASE+12*ops[i].cout;
            assert(end<=PARAM_END-BASE);
        }
    }
    read_file(argv[2],ram,end);
    for (int j=9;j<argc;j++) {
        memset(ram+(PARAM_END-BASE),0x5a,sizeof ram-(PARAM_END-BASE));
        read_file(argv[j],tensor(TN_A,224*224*4),224*224*4);
        for (unsigned i=0;i<count;i++) {
            size_t bytes;
            execute(ops+i,0,&bytes);
        }
        for (int i=3;i<9;i+=2) {
            size_t size=strtoul(argv[i+1],NULL,0);
            assert(fwrite(tensor(strtoul(argv[i],NULL,0),size),1,size,stdout)==size);
        }
    }
    return 0;
}
