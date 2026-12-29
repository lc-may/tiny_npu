#include "tiny_npu.h"
#include "soc_map.h"

/* Half-open intervals in SDRAM. Use 64-bit lengths for validating the
 * full shapes, then perform the tile copies with native word addresses. */
typedef struct { uint32_t base; uint64_t size; } tn_range;

static int valid_range(tn_range r) {
    return r.base>=SDRAM_BASE && !(r.base&3u) && r.size &&
           (uint64_t)r.base+r.size<=SDRAM_BASE+SDRAM_SIZE;
}

static int overlaps(tn_range a,tn_range b) {
    return a.base<(uint64_t)b.base+b.size && b.base<(uint64_t)a.base+a.size;
}

static unsigned smaller(unsigned a,unsigned b) { return a<b?a:b; }

static void pack_tile(const tn_op_desc *d,const tn_op_desc *t,unsigned oy,unsigned ox,unsigned s) {
    unsigned words=(d->cin+3u)/4u;
    uint32_t fill=(uint8_t)d->zx*0x01010101u;
    volatile const uint32_t *src=(volatile const uint32_t *)d->x;
    volatile uint32_t *dst=(volatile uint32_t *)TN_A;
    int top=(int)(s*oy)-(int)d->top-(int)(s-1u);
    int left=(int)(s*ox)-(int)d->left-(int)(s-1u);
    for (unsigned y=0;y<t->hin;y++) {
        int sy=top+(int)y;
        for (unsigned x=0;x<t->win;x++) {
            int sx=left+(int)x;
            if (sy<0 || sy>=d->hin || sx<0 || sx>=d->win) {
                for (unsigned c=0;c<words;c++) *dst++=fill;
            } else {
                volatile const uint32_t *pixel=src+((unsigned)sy*d->win+(unsigned)sx)*words;
                for (unsigned c=0;c<words;c++) *dst++=pixel[c];
            }
        }
    }
}

static void stitch_tile(const tn_op_desc *d,const tn_op_desc *t,
                        unsigned oy,unsigned ox,unsigned h,unsigned w) {
    unsigned words=d->cout/4u;
    volatile const uint32_t *src=(volatile const uint32_t *)TN_B;
    volatile uint32_t *dst=(volatile uint32_t *)d->y;
    for (unsigned y=0;y<h;y++) {
        /* Local output index (1,1) is the first valid global output.
         * Ignore the exterior output row/column produced by local SAME. */
        volatile const uint32_t *row=src+((y+1u)*t->wout+1u)*words;
        volatile uint32_t *out=dst+((oy+y)*d->wout+ox)*words;
        for (unsigned i=0;i<w*words;i++) out[i]=row[i];
    }
}

int tn_conv3_tiled(const tn_op_desc *full,unsigned tile_h,unsigned tile_w,
                   uint32_t timeout_clocks,tn_report *report) {
    tn_report total={0};
    if (report) *report=total;
    if (!full || !tile_h || !tile_w) return TN_INVALID;
    const tn_op_desc d=*full;
    unsigned op=d.cmd&255u, s=(d.cmd>>TN_STEP_SHIFT)&3u;
    if ((op!=TN_CONV3 && op!=TN_DW && op!=TN_DENSE3) ||
        (s!=1u && s!=2u) || d.cmd>>24!=1u || (d.cmd&TN_F_ADD) || d.rhs ||
        !d.hin || !d.win || !d.cin || !d.cout || d.cin>1280 || d.cout>1280 ||
        (op==TN_CONV3 ? d.cin!=3u : (d.cin&3u)) || (d.cout&3u) ||
        (op==TN_DW && d.cin!=d.cout) ||
        d.hout!=(d.hin+s-1u)/s || d.wout!=(d.win+s-1u)/s ||
        d.bottom!=1u || d.right!=1u ||
        !(d.top==1u || (s==2u && !(d.hin&1u) && !d.top)) ||
        !(d.left==1u || (s==2u && !(d.win&1u) && !d.left)))
        return TN_INVALID;
    tile_h=smaller(tile_h,d.hout);
    tile_w=smaller(tile_w,d.wout);
    unsigned th=s*tile_h+2u, tw=s*tile_w+2u;
    uint64_t xi=(d.cin+3u)&~3u;
    uint64_t local_x=(uint64_t)th*tw*xi;
    uint64_t local_y=(uint64_t)((th+s-1u)/s)*((tw+s-1u)/s)*d.cout;
    uint32_t slot_bytes=TN_B-TN_A;
    if (th>224u || tw>224u || local_x>slot_bytes || local_y>slot_bytes)
        return TN_INVALID;
    tn_range used[]={
        {d.x,(uint64_t)d.hin*d.win*xi},
        {d.y,(uint64_t)d.hout*d.wout*d.cout},
        {d.weights,(uint64_t)9u*(op==TN_DW?1u:d.cin)*d.cout},
        {d.qparams,(uint64_t)12u*d.cout},
        {TN_A,local_x},
        {TN_B,local_y},
        {TN_LIST,sizeof(tn_op_desc)}
    };
    for (unsigned i=0;i<sizeof(used)/sizeof(used[0]);i++) {
        if (!valid_range(used[i])) return TN_INVALID;
        for (unsigned j=0;j<i;j++) if (overlaps(used[i],used[j])) return TN_INVALID;
    }
    if (tn_poll(0)==TN_PENDING) return TN_BUSY;
    unsigned count=0;
    for (unsigned oy=0;oy<d.hout;oy+=tile_h) {
        unsigned h=smaller(tile_h,d.hout-oy);
        for (unsigned ox=0;ox<d.wout;ox+=tile_w) {
            unsigned w=smaller(tile_w,d.wout-ox);
            tn_op_desc t=d;
            t.x=TN_A; t.y=TN_B;
            t.hin=s*h+2u; t.win=s*w+2u;
            t.hout=(t.hin+s-1u)/s; t.wout=(t.win+s-1u)/s;
            t.top=t.bottom=t.left=t.right=1;
            pack_tile(&d,&t,oy,ox,s);
            *(volatile tn_op_desc *)TN_LIST=t;
            tn_report part={0};
            int rc=tn_submit(TN_LIST,1);
            if (!rc) rc=tn_wait(timeout_clocks,&part);
            total.index=count++;
            total.status=part.status;
            total.clock_hz=part.clock_hz;
            if (rc) { if (report) *report=total; return rc; }
            /* Reject counter wrap rather than silently underestimate runtime. */
            if (UINT32_MAX-total.clocks<part.clocks ||
                UINT32_MAX-total.fetch_clocks<part.fetch_clocks ||
                UINT32_MAX-total.exec_clocks<part.exec_clocks ||
                UINT32_MAX-total.read_words<part.read_words ||
                UINT32_MAX-total.write_words<part.write_words) return TN_FAILED;
            total.clocks+=part.clocks;
            total.fetch_clocks+=part.fetch_clocks;
            total.exec_clocks+=part.exec_clocks;
            total.read_words+=part.read_words;
            total.write_words+=part.write_words;
            stitch_tile(&d,&t,oy,ox,h,w);
            if (report) *report=total;
        }
    }
    return TN_OK;
}
