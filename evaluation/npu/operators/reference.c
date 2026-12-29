/* Host-only differential test of the operator ABI, not a TFLite interpreter.
 * The input is the command stream produced by program.py for this test.
 * Explicit: sum((x-zx)*w). Fused: sum(x*w) with zero point folded into bias.
 * No model binaries, external dependencies or FPGA accesses are required.
 */
#include "tiny_npu_ops.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define BASE 0x30000000u
#define PARAM_END 0x30390000u
#define LIST 0x30750000u
#define SLOT 0x140000u
#ifdef TN_YOLO
#include <math.h>
#define MAX_OPS 1024
static int use_packed;
#else
#define MAX_OPS 99
#endif
static int8_t ram[8u<<20];
static uint32_t rng;
static uint32_t random_word(void) {
    rng = 1664525u * rng + 1013904223u;
    return rng;
}
static unsigned align4(unsigned n) { return (n+3u)&~3u; }
static int8_t *tensor(uint32_t a, size_t bytes) {
#ifdef TN_YOLO
    if (a>=TN_YOLO_SCRATCH) {
        assert(a<BASE+sizeof ram && a%TN_YOLO_SLOT_BYTES==0 && bytes<=TN_YOLO_SLOT_BYTES);
        return ram+(a-BASE);
    }
#endif
    assert(a>=PARAM_END && a<LIST && (a-PARAM_END)%SLOT==0 && bytes<=SLOT);
    return ram+(a-BASE);
}
static int clamp(int v,int lo,int hi) { return v<lo?lo:(v>hi?hi:v); }
/* Round nearest with ties away from zero, for this prototype only. */
static int div_nearest(int64_t n, uint32_t d) {
    assert(d);
    int64_t v = ((n<0?-n:n)+d/2)/d;
    assert(v<=INT_MAX);
    return (int)(n<0?-v:v);
}
static int scale(int v, uint32_t mul, uint32_t shift) {
    assert(mul<=INT_MAX && shift<32);
    return div_nearest((int64_t)v*mul,1u<<shift);
}
static int residual(const tn_op_desc *d, int lhs, int rhs) {
    return clamp(scale(lhs-d->zm,d->lhs_mul,d->lhs_shift) +
                 scale(rhs-d->zr,d->rhs_mul,d->rhs_shift) + d->zy,-128,127);
}
static unsigned load(const char *path, tn_op_desc *cmd) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); exit(1); }
    assert(!fseek(f,0,SEEK_END));
    long bytes=ftell(f);
    assert(bytes>0 && bytes%64==0 && bytes<=MAX_OPS*64);
    rewind(f);
    unsigned n=bytes/64;
    assert(fread(cmd,64,n,f)==n);
    fclose(f);
    return n;
}

#ifdef TN_YOLO
static void route_reference(const tn_op_desc *d, const int8_t *x, int8_t *y) {
    const int ci=d->cin, co=d->cout, step=(d->cmd>>16)&3, op=d->cmd&255;
    assert(ci%4==0 && co%4==0 && d->zx==d->zy && x!=y);
    const int8_t *r=NULL;
    if (op==TN_CONCAT) {
        assert(co>ci && d->zr==d->zx);
        r=tensor(d->rhs,d->hin*d->win*(co-ci));
        assert(y!=r);
    } else if (op==TN_SLICE) {
        assert(d->lhs_mul%4==0 && d->lhs_mul+co<=(unsigned)ci);
    } else assert(co==(op==TN_IM2COL3 ? 9*ci : ci));
    if (op==TN_SILU) assert(!d->zx);
    const int scale_up=op==TN_UP2 ? 2 : 1;
    assert(d->hout==scale_up*((d->hin+step-1)/step));
    assert(d->wout==scale_up*((d->win+step-1)/step));
    for (int h=0;h<d->hout;h++) for (int w=0;w<d->wout;w++) {
        const int p=h*d->wout+w;
        for (int c=0;c<co;c++) {
            int v;
            switch (op) {
                case TN_UP2: v=x[((h/2)*d->win+w/2)*ci+c]; break;
                case TN_CONCAT: v=c<ci ? x[p*ci+c] : r[p*(co-ci)+c-ci]; break;
                case TN_SLICE: v=x[p*ci+d->lhs_mul+c]; break;
                case TN_MAX5:
                    v=-128;
                    for (int i=h-2;i<=h+2;i++) for (int j=w-2;j<=w+2;j++) {
                        if (i<0 || j<0 || i>=d->hin || j>=d->win) continue;
                        int t=x[(i*d->win+j)*ci+c];
                        if (v<t) v=t;
                    }
                    break;
                case TN_IM2COL3: {
                    int i=step*h+c/ci/3-d->top, j=step*w+c/ci%3-d->left;
                    v=(i<0 || j<0 || i>=d->hin || j>=d->win) ?
                        d->zx : x[(i*d->win+j)*ci+c%ci];
                    break;
                }
                case TN_SILU: {
                    double q=x[p*ci+c];
                    v=(int)round(q/(1+exp(-q/16.0)));
                    break;
                }
                default: abort();
            }
            y[p*co+c]=(int8_t)v;
        }
    }
}
#endif
static int8_t *execute(const tn_op_desc *d, int folded, size_t *length) {
    unsigned op=d->cmd&255, s=(d->cmd>>TN_STEP_SHIFT)&3;
    unsigned ci=d->cin, co=d->cout, xi=align4(ci), yo=align4(co);
    assert(d->cmd>>24==1 && op>=TN_CONV3 && (s==1||s==2));
    assert(ci && co && ci<=1280 && co<=1280 && d->win && d->hin && d->wout && d->hout);
    size_t in=(size_t)d->hin*d->win*xi, out=(size_t)d->hout*d->wout*yo;
    int8_t *x=tensor(d->x,in), *y=tensor(d->y,out);
#ifdef TN_YOLO
    if (op==TN_SOFTMAX) {
        assert(ci==co && x!=y && d->hin==1 && d->win==1 && in==out);
        assert(d->zy==-128 && d->weights>=BASE && d->weights<=PARAM_END-1024);
        uint32_t table[256],exp[1280];
        memcpy(table,ram+(d->weights-BASE),sizeof(table));
        int top=-128;
        for (unsigned i=0;i<ci;i++) if (x[i]>top) top=x[i];
        uint32_t sum=0;
        for (unsigned i=0;i<ci;i++) {
            uint32_t e=table[top-x[i]];
            exp[i]=e>(1u<<20)?(1u<<20):e;
            sum+=exp[i];
        }
        memset(y,0x80,out);
        if (sum) for (unsigned i=0;i<ci;i++) {
            uint32_t v=((exp[i]<<8)+(sum>>1))/sum;
            y[i]=(int)(v>255?255:v)-128;
        }
        *length=out;
        return y;
    }
    if (op==TN_MUL) {
        unsigned mode=d->rhs_mul;
        size_t len=mode==TN_ELEMENTWISE?in:mode==TN_CHANNEL?ci:4;
        const int8_t *rhs=tensor(d->rhs,len);
        assert(in==out && x!=y && y!=rhs && mode<=TN_SCALAR && !d->rhs_shift);
        for (size_t i=0;i<out;i++) {
            int product=(x[i]-d->zx)*(rhs[mode==TN_SCALAR?0:i%len]-d->zr);
            int64_t raw=(int64_t)product*d->lhs_mul;
            int64_t unit=1LL<<d->lhs_shift;
            int64_t value=(llabs(raw)+unit/2)/unit;
            value=d->zy+(raw<0?-value:value);
            y[i]=value>127?127:value< -128?-128:value;
        }
        *length=out;
        return y;
    }
    if (op==TN_LUT) {
        assert(!d->lhs_mul || (d->lhs_mul==16 && ci==16));
        assert(in==out && x!=y && d->weights>=BASE && d->weights<=PARAM_END-(d->lhs_mul?4096:256));
        const int8_t *table=ram+(d->weights-BASE);
        for (size_t i=0;i<out;i++)
            y[i]=table[(d->lhs_mul?256*(i%ci):0)+(uint8_t)x[i]];
        *length=out;
        return y;
    }
    if (op==TN_MAXPOOL || op==TN_AVGPOOL) {
        const int kh=(d->lhs_mul>>8)&255, kw=d->lhs_mul&255;
        assert(x!=y && ci==co && d->zx==d->zy && kh>=1 && kh<=5 && kw>=1 && kw<=5);
        assert((d->hin+d->top+d->bottom-kh)/s+1==d->hout);
        assert((d->win+d->left+d->right-kw)/s+1==d->wout);
        for (int h=0;h<d->hout;h++) for (int w=0;w<d->wout;w++)
            for (int c=0;c<(int)ci;c++) {
                int sum=0, count=0, best=-128;
                for (int ky=0;ky<kh;ky++) for (int kx=0;kx<kw;kx++) {
                    int i=h*(int)s+ky-d->top, j=w*(int)s+kx-d->left;
                    if (i<0 || j<0 || i>=d->hin || j>=d->win) continue;
                    int v=x[(i*d->win+j)*ci+c];
                    sum+=v;
                    count++;
                    if (v>best) best=v;
                }
                assert(count);
                y[(h*d->wout+w)*co+c]=op==TN_MAXPOOL?best:div_nearest(sum,count);
            }
        *length=out;
        return y;
    }
    if (op>=TN_UP2 && op<=TN_SILU) {
        *length=out;
        route_reference(d,x,y);
        return y;
    }
#endif
    assert(op<=TN_FC || op==TN_DENSE3 || op==TN_DW5);
    int8_t *r=d->rhs ? tensor(d->rhs,out) : NULL;
    assert(y!=x && y!=r);
    assert((r!=NULL)==(op==TN_ADD || (d->cmd&TN_F_ADD)!=0));
    memset(y,d->zy,out);
    *length=out;
    if (op==TN_RELU6 || op==TN_ADD) {
        assert(in==out && d->zm==d->zx);
        for (size_t i=0;i<out;i++)
            y[i]=r?residual(d,x[i],r[i]):clamp(x[i],d->clip_min,d->clip_max);
        return y;
    }
    if (op==TN_GAP) {
        assert(ci==co && d->hout*d->wout==1 && d->zx==d->zy);
        for (unsigned c=0;c<ci;c++) {
            int sum=0;
            for (size_t i=c;i<in;i+=xi) sum+=x[i]-d->zx;
            y[c]=clamp(div_nearest(sum,d->hin*d->win)+d->zy,-128,127);
        }
        return y;
    }
    int dw=op==TN_DW || op==TN_DW5;
    int side=op==TN_DW5?5:(op==TN_CONV3 || op==TN_DW || op==TN_DENSE3)?3:1;
    unsigned depth=dw ? 1:ci, k=side*side*depth;
    assert((!dw || ci==co) && (op!=TN_CONV3 || ci==3));
    assert((d->hin+d->top+d->bottom-side)/s+1==d->hout);
    assert((d->win+d->left+d->right-side)/s+1==d->wout);
    assert(d->weights>=BASE && d->qparams==d->weights+k*yo);
    assert(d->qparams+(size_t)yo*sizeof(tn_qparam)<=(d->weights>=TN_PARAM2?LIST:PARAM_END));
    int8_t *weights=ram+(d->weights-BASE);
    // DMA reads full OC4 records even when the final output group has
    // unused lanes. Padding must have valid (zero) multiplier/shift words.
#ifdef TN_YOLO
    if (!use_packed)
#endif
    {
        memset(ram+(d->qparams-BASE),0,yo*sizeof(tn_qparam));
        for (unsigned i=0;i<k*yo;i++) weights[i]=(int)(random_word()%7)-3;
        for (unsigned c=0;c<co;c++) {
            tn_qparam q={(int)(random_word()%513)-256, 1+(c%3), 3u+(k>32)+(k>128)+(k>512)};
            memcpy(ram+(d->qparams-BASE)+c*sizeof q,&q,sizeof q);
        }
    }
    for (unsigned c=0;c<co;c++) {
        tn_qparam q;
        memcpy(&q,ram+(d->qparams-BASE)+c*sizeof q,sizeof q);
        const int8_t *w=weights+(c/4)*k*4+c%4;
        int bias=q.bias;
        if (folded) for (unsigned i=0;i<k;i++) bias-=d->zx*w[4*i];
        for (int oh=0;oh<d->hout;oh++) for (int ow=0;ow<d->wout;ow++) {
            int acc=bias;
            for (int a=0;a<side;a++) for (int b=0;b<side;b++) {
                int iy=oh*(int)s+a-d->top, ix=ow*(int)s+b-d->left;
                int border=iy<0 || ix<0 || iy>=d->hin || ix>=d->win;
                unsigned off=(a*side+b)*depth;
                for (unsigned j=0;j<depth;j++) {
                    int val=border?d->zx:x[(iy*d->win+ix)*xi+(dw?c:j)];
                    acc+=(folded?val:val-d->zx)*w[(off+j)*4];
                }
            }
            size_t pos=(oh*d->wout+ow)*yo+c;
            int mid=clamp(scale(acc,q.mul,q.shift)+d->zm,-128,127);
            if (d->cmd&TN_F_RELU6) mid=clamp(mid,d->clip_min,d->clip_max);
#ifdef TN_YOLO
            if (d->cmd&TN_F_SILU) {
                assert(!d->zm && !d->zy && !r && !(d->cmd&TN_F_RELU6));
                mid=(int)round(mid/(1+exp(-mid/16.0)));
            }
#endif
            if (r) mid=residual(d,mid,r[pos]);
            y[pos]=mid;
        }
    }
    return y;
}
#ifndef TN_REFERENCE_LIB
int main(int argc, char **argv) {
    assert(argc==4);
    assert(div_nearest(-1,2)==-1 && div_nearest(3,2)==2);
    const tn_op_desc example={.zm=5,.zr=-3,.zy=-7,.lhs_mul=3,.lhs_shift=2,.rhs_mul=5,.rhs_shift=3};
    assert(residual(&example,7,1)==-2 && residual(&example,-128,-128)==-128);
    int8_t *gold[MAX_OPS]={0};
    size_t sizes[MAX_OPS]={0};
    for (int mode=0;mode<3;mode++) {
        tn_op_desc cmd[MAX_OPS];
        unsigned n=load(argv[mode+1],cmd), logical=0;
        assert(n==(mode==0?99:mode==1?64:54));
        memset(ram,0xa5,sizeof ram);
        rng=12345;
        unsigned len=cmd[0].hin*cmd[0].win*align4(cmd[0].cin);
        int8_t *image=tensor(cmd[0].x,len);
        for(unsigned i=0;i<len;i++) image[i]=(int)(random_word()>>24)-128;
        for (unsigned j=0;j<n;j++) {
            size_t bytes;
            int8_t *out=execute(&cmd[j],mode!=0,&bytes);
            if (cmd[j].cmd&(TN_F_RELU6|TN_F_ADD)) logical++;
            assert(logical<MAX_OPS);
            if (!mode) {
                gold[logical]=malloc(bytes);
                assert(gold[logical]);
                memcpy(gold[logical],out,bytes);
                sizes[logical]=bytes;
            } else if (bytes!=sizes[logical] || memcmp(gold[logical],out,bytes)) {
                fprintf(stderr,"mismatch %s instruction %u / logical %u\n",argv[mode+1],j,logical);
                return 1;
            }
            logical++;
        }
        assert(logical==MAX_OPS);
    }
    for(unsigned i=0;i<MAX_OPS;i++) free(gold[i]);
    printf("PASS %s: 64+54 output tensors equal explicit reference\n",argv[3]);
    return 0;
}
#endif
