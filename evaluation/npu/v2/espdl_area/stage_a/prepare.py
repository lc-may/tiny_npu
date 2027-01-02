"""Materialize the temporary stage A area experiment. Never program these builds.

The MOVE descriptor is experimental and the metadata validation is incomplete.
Only guard and shared check the broad tensor windows. No production source or
board image is overwritten. Run in the repository root.
"""

import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mode", choices=("stride", "serial", "guard", "shared"))
mode = p.parse_args().mode
folder = Path("work") / ("stage_a_" + mode)
folder.mkdir(exist_ok=True)


def save(name, text):
    (folder / name).write_text(text, encoding="utf-8")


def edit(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


build = Path("fpga/build.tcl").read_text(encoding="utf-8")
build = build.replace("add_file ../tangnano20k.", "add_file ../../fpga/tangnano20k.")
for file in ("tn_softmax", "tn_engine"):
    build = edit(build, "add_file ../../rtl/npu/v2/compute/" + file + ".sv", "add_file " + file + ".sv")
eng = Path("rtl/npu/v2/compute/tn_engine.sv").read_text(encoding="utf-8")
eng = edit(
    eng,
    "wire row_softmax=op==20 && d[511:480]==32'h534d;",
    """wire row_softmax=op==20 && (d[511:480]==32'h534d ||
        d[511:484]==28'h535 && d[480] && !d[483]);""",
)
eng = edit(eng, "|| |d[479:384]", "|| |d[415:384] || (d[487:480]!=8'h57 && |d[479:416])")
if mode in ("serial", "shared"):
    begin = eng.index("window<=op==21 ||")
    end = eng.index(";", begin)
    eng = eng[:begin] + "window<=op==21" + eng[end:]
    eng = edit(eng, ".d(d),.pitch(pitch_words[10:0])", ".d({d[511:8],8'd21}),.pitch(pitch_words[10:0])")
sm = Path("rtl/npu/v2/compute/tn_softmax.sv").read_text(encoding="utf-8")
sm = edit(
    sm,
    "reg [2:0] div_bit;",
    """reg [3:0] div_bit;
    wire [3:0] bits = !row_mode ? 8 : d[487:480]==8'h51 ? 8 :
        d[487:480]==8'h53 ? 9 : d[487:480]==8'h55 ? 11 : 7;
    wire copy2d = d[487:480]==8'h57;
    localparam [4:0] MOVE_START=20, MOVE_READ=21, MOVE_WAIT=22, MOVE_WRITE=23, MOVE_ACK=24;
    wire [20:0] read_gap={{5{d[431]}},d[416+:16]};
    wire [20:0] write_gap={{5{d[447]}},d[432+:16]};
    wire [20:0] read_delta=remaining==4 ? read_gap : 21'd1;
    wire [20:0] write_delta=remaining==4 ? write_gap : 21'd1;
    wire half_even=d[487:484]==5 && d[88];""",
)
sm = edit(
    sm, "assign req=state==TABLE_REQ", "assign req=state==MOVE_READ || state==MOVE_WRITE || state==TABLE_REQ"
)
sm = edit(sm, "assign wr=state==WRITE_REQ;", "assign wr=state==MOVE_WRITE || state==WRITE_REQ;")
sm = edit(
    sm,
    "state<=TABLE_REQ;\n        end else if (active) case(state)",
    """state<=copy2d ? MOVE_START : TABLE_REQ;
        end else if (active) case(state)
            MOVE_START: begin
                read_ptr<=x_base+{5'd0,d[64+:16]};
                write_ptr<=write_ptr+{5'd0,d[80+:16]};
                table_index<=d[208+:8];
                state<=MOVE_READ;
            end
            MOVE_READ: if (ready) state<=MOVE_WAIT;
            MOVE_WAIT: if (ack) begin
                output_word<=rdata;
                read_ptr<=read_ptr+read_delta;
                state<=MOVE_WRITE;
            end
            MOVE_WRITE: if (ready) state<=MOVE_ACK;
            MOVE_ACK: if (ack) begin
                write_ptr<=write_ptr+write_delta;
                if (remaining==4) begin
                    remaining<=channels;
                    table_index<=table_index-1'b1;
                    state<=table_index==1 ? FINISH : MOVE_READ;
                end else begin
                    remaining<=remaining-4;
                    state<=MOVE_READ;
                end
            end""",
)
sm = edit(sm, "div_bit<={2'b0,row_mode};", "div_bit<=bits;")
sm = edit(
    sm,
    "quotient<={quotient[6:0],subtract_ok};",
    "quotient<=row_mode && quotient[6] ? 8'd127 : {quotient[6:0],subtract_ok};",
)
sm = edit(sm, "div_bit<=div_bit+1'b1;", "div_bit<=div_bit-1'b1;")
sm = edit(sm, "if (div_bit==7)", "if (div_bit==1)")
sm = edit(
    sm,
    "probability<=subtract_ok && quotient!=limit ?",
    "probability<=subtract_ok && quotient!=limit && (!half_even || |trial[30:0] || quotient[0]) ?",
)
if mode in ("stride", "serial", "guard", "shared"):
    sm = edit(sm, "remaining==4 ? read_gap : 21'd1;", "remaining==4 ? read_gap : {{5{d[463]}},d[448+:16]};")
    sm = edit(sm, "remaining==4 ? write_gap : 21'd1;", "remaining==4 ? write_gap : {{5{d[479]}},d[464+:16]};")
    sm = edit(sm, "output_word<=rdata;", "output_word<=d[321] ? 32'd0 : rdata;")
if mode in ("guard", "shared"):
    # Additional limits for Q22 and reject MOVE requests outside tensor windows.
    eng = edit(
        eng,
        "(row_softmax && (hi!=1",
        """(row_softmax && d[487:484]==4'h5 && d[487:480]!=8'h57 && d[239:224]>400) ||
            (row_softmax && (hi!=1""",
    )
    eng = edit(
        eng,
        "wire route_req,route_wr,route_done;",
        """wire route_req,route_wr,route_done;
    wire move_fault;""",
    )
    eng = edit(eng, ".done(route_done),", ".move_fault(move_fault),.done(route_done),")
    eng = edit(
        eng,
        "if (window ? win_done : route_finished)",
        "if (op==20 && move_fault) state<=ERROR; else if (window ? win_done : route_finished)",
    )

    route = Path("rtl/npu/v2/compute/tn_route.sv").read_text(encoding="utf-8")
    route = edit(route, "output wire done, req, wr,", "output wire done, req, wr, move_fault,")
    route = edit(route, "tn_softmax u_softmax(", "tn_softmax u_softmax(.move_fault(move_fault),")
    save("tn_route.sv", route)
    build = edit(build, "add_file ../../rtl/npu/v2/compute/tn_route.sv", "add_file tn_route.sv")

    sm = edit(sm, "output wire req, wr, done,", "output wire req, wr, done, move_fault,")
    sm = edit(
        sm,
        "wire [20:0] exp_value=|table_q[31:20] ? 21'h100000 : {1'b0,table_q[19:0]};",
        """wire [22:0] exp_value= d[487:484]==4'h5 ?
        (|table_q[31:22] ? 23'h400000 : {1'b0,table_q[21:0]}) :
        (|table_q[31:20] ? 23'h100000 : {3'b0,table_q[19:0]});""",
    )
    sm = sm.replace("{10'b0,exp_value}", "{8'b0,exp_value}")
    sm = edit(
        sm,
        "assign req=state==MOVE_READ || state==MOVE_WRITE || state==TABLE_REQ",
        """wire moving=state==MOVE_READ || state==MOVE_WRITE;
    assign move_fault=moving && !(addr>=21'he4000 && (addr<21'h1d4000 || addr>=21'h1d8000));
    assign req=(moving && !move_fault) || state==TABLE_REQ""",
    )
    sm = edit(sm, "read_ptr<=x_base+{5'd0,d[64+:16]};", "read_ptr<=x_base+{2'b0,d[324+:3],d[64+:16]};")
    sm = edit(
        sm, "write_ptr<=write_ptr+{5'd0,d[80+:16]};", "write_ptr<=write_ptr+{2'b0,d[328+:3],d[80+:16]};"
    )
save("tn_softmax.sv", sm)
save("tn_engine.sv", eng)
save("area.tcl", "set npu 1\nset npu_version 2\n" + build)
