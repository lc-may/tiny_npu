"""Compare matched EW and channel-view programs after running dv/run_p5.sh."""
import csv
from pathlib import Path
import sys

from dv.p5_vectors import cases

ROOT = Path("work/p5")


def counters(path):
    count, _, cycles, read, write = map(int, Path(str(path) + ".stats").read_text().split())
    if count * 64 != path.stat().st_size:
        raise ValueError(f"{path}: command count mismatch")
    return count, cycles, read * 4, write * 4


def compare(name, ref, cur):
    # Both programs run on the same RTL. The caller verifies all intermediate
    # outputs against dv.p5_vectors or the three heads against dv.p5_ped.
    n, old_cycles, old_rd, old_wr = counters(ref)
    m, cycles, rd, wr = counters(cur)
    return (name, n, m, old_cycles, cycles, f"{old_cycles/cycles:.4f}",
            f"{(cycles/old_cycles-1)*100:.3f}", old_rd, old_wr, rd, wr,
            old_rd + old_wr - rd - wr)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("baseline", "base_ops", "optimized_ops", "base_cycles",
                     "optimized_cycles", "speedup", "delta_cycles_pct", "base_read_B", "base_write_B",
                     "optimized_read_B", "optimized_write_B", "saved_B"))
    pairs = [(c.name, "vectors") for c in cases() if c.name.endswith(("_base", "_native"))]
    for name, folder in sorted(pairs + [("ped_base", "ped")]):
        current = name.rsplit("_", 1)[0] + "_p5.cmd"
        writer.writerow(compare(name, ROOT / folder / (name + ".cmd"), ROOT / folder / current))


if __name__ == "__main__":
    main()
