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

print(f"Sipeed NESTang {COMMIT} -> {DEST}")
