"""Stage the Sipeed NESTang RTL without changing the upstream checkout."""
from pathlib import Path
import hashlib
import os
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "work/sipeed"
LOCAL = Path(os.getenv("SIPEED_EXAMPLES", ROOT.parent / "examples"))
COMMIT = "e23949a0a77381b94960cbc4e97a7c5e5ba8d222"
ORIGIN = f"https://raw.githubusercontent.com/sipeed/TangNano-20K-example/{COMMIT}"


def source(path, blob):
    rel = "nestang/src/" + path
    candidate = LOCAL / rel
    if candidate.exists():
        raw = candidate.read_bytes()
    else:
        with urlopen(f"{ORIGIN}/{rel}", timeout=30) as response:
            raw = response.read()
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != blob:
        raise ValueError(f"Expected the pinned Sipeed source at {rel}. Check SIPEED_EXAMPLES.")
    return raw.decode("utf-8")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected upstream source at {old!r}")
    return text.replace(old, new)


DEST.mkdir(exist_ok=True, parents=True)
pll = source("gowin_rpll_nes/gowin_rpll.v", "2bbd4dc75ed9403358499d7fb06a74227e857570")
rtl = source("sdram.v", "32d98f495160c4167c0c0841b05df2944c2bbcf2")
# Preserve the vendor example's command and timing state machines. Adapt only
# the write bus, byte mask and reset values for a stallable AHB data phase.
rtl = replace_once(rtl, "input       [7:0] din,", "input [31:0] din, input [3:0] wstrb,")
start = rtl.index("SDRAM_DQM <= addr[1:0]")
end = rtl.index("off <= addr[1:0];", start)
rtl = rtl[:start] + "SDRAM_DQM <= ~wstrb;\n            " + rtl[end:]
rtl = replace_once(rtl, "dq_out <= {din,din,din,din};", "dq_out <= din;")
rtl = replace_once(rtl, "state <= INIT;", """state <= INIT;
        data_ready <= 1'b0;
        {SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE} <= CMD_NOP;""")
(DEST / "sdram.v").write_text("// Staged by fpga/prepare_sdram.py from " + ORIGIN +
                              "/nestang/src/sdram.v (32-bit write port)\n" + rtl)
(DEST / "gowin_rpll.v").write_text(pll)

# -Npu only. CLKOUT and its 180-degree companion drive logic and SDRAM.
# CLKOUTD divides that same PLL by two for the unmodified CPU/UART domain.
fast = replace_once(pll, "(clkout, clkoutp, lock,", "(clkout, clkoutp, clkcpu, lock,")
fast = replace_once(fast, "wire clkoutd_o;", "output clkcpu;")
fast = replace_once(fast, ".CLKOUTD(clkoutd_o)", ".CLKOUTD(clkcpu)")
fast = replace_once(fast, "rpll_inst.FBDIV_SEL = 0;", "rpll_inst.FBDIV_SEL = 1;")
fast = replace_once(fast, "rpll_inst.ODIV_SEL = 32;\n\n// 27 -> 37.8",
                    "rpll_inst.ODIV_SEL = 16;\n\n// 27 -> 37.8")
(DEST / "npu_pll.v").write_text(fast)

# Retain the Sipeed initialization, BL=1 mode, refresh and write sequences.
# Chain READ commands while the next column stays in the activated row.
# Insert a NOP (cycle 0) between columns. The board fails the directed
# bias/scale pattern with adjacent READs at 54 MHz, despite passing RTL.
# Each READ returns DQ at the existing CAS=2 sample point. Auto-precharge
# only the last column. A single read follows exactly the original schedule.
stream = replace_once(rtl, "input             rd,", """input more_columns,
    output read_column,
    input             rd,""")
stream = replace_once(stream, "reg [3:0] cycle;", """reg [3:0] cycle;
reg [1:0] read_delay;
assign read_column = state==READ && cycle==T_RCD;""")
stream = replace_once(stream, "casex ({state, cycle})", """read_delay <= {read_delay[0], read_column};
    data_ready <= read_delay[1];
    casex ({state, cycle})""")
stream = replace_once(stream, """{READ, T_RCD}: begin
            {SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE} <= CMD_Read;
            SDRAM_A[10] <= 1'b1;""", """{READ, T_RCD}: begin
            {SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE} <= CMD_Read;
            if (more_columns) cycle <= 4'd0;
            SDRAM_A[10] <= !more_columns;""")
stream = replace_once(stream, """{READ, T_RCD+CAS}: begin
            data_ready <= 1'b1;
        end""", "")
stream = replace_once(stream, "state <= INIT;\n        data_ready", "state <= INIT;\n        read_delay <= 0;\n        data_ready")
# P0 keeps BL=1. The final WRITE still observes the original tWR/tRP.
# An intermediate WRITE leaves the row open, with a NOP before the next column.
stream = replace_once(stream, "input more_columns,", """input more_columns,
`ifdef TN_P0_CHAIN
    input more_writes, output write_column,
`endif""")
stream = replace_once(stream, "assign read_column =", """`ifdef TN_P0_CHAIN
assign write_column = state==WRITE && cycle==T_RCD;
`endif
assign read_column =""")
stream = replace_once(stream, """{WRITE, T_RCD}: begin
            {SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE} <= CMD_Write;
            SDRAM_A[10] <= 1'b1;""", """{WRITE, T_RCD}: begin
            {SDRAM_nRAS, SDRAM_nCAS, SDRAM_nWE} <= CMD_Write;
`ifdef TN_P0_CHAIN
            if (more_writes) cycle <= 4'd0;
            SDRAM_A[10] <= !more_writes;
`else
            SDRAM_A[10] <= 1'b1;
`endif
""")
(DEST / "sdram_stream.v").write_text(stream)
print(f"Sipeed NESTang {COMMIT} -> {DEST}")
