"""Compare matched P4/P5 traces and counters from dv/run_p5.sh."""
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


def compare(name, ref, cur, replay):
    # Also compare P4 binaries executed unchanged on P5, including intermediate data.
    for suffix in ("", ".rgbx", ".params", ".rhs", ".tensors"):
        a, b = (Path(str(path) + suffix) for path in (ref, replay))
        if suffix == ".rhs" and not a.exists() and not b.exists():
            continue
        if a.read_bytes() != b.read_bytes():
            raise ValueError(f"{name}: mismatched P4/P5 baseline {suffix}")
    n, old_cycles, old_rd, old_wr = counters(ref)
    m, cycles, rd, wr = counters(cur)
    count, replay_cycles, replay_rd, replay_wr = counters(replay)
    if (n, old_rd, old_wr) != (count, replay_rd, replay_wr):
        raise ValueError(f"{name}: legacy command traffic changed")
    return (name, n, m, old_cycles, replay_cycles, cycles, f"{old_cycles/cycles:.4f}",
            f"{(cycles/old_cycles-1)*100:.3f}", old_rd, old_wr, rd, wr,
            old_rd + old_wr - rd - wr)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("baseline", "p4_ops", "p5_ops", "p4_cycles", "p5_legacy_cycles",
                     "p5_cycles", "speedup", "delta_cycles_pct", "p4_read_B", "p4_write_B",
                     "p5_read_B", "p5_write_B", "saved_B"))
    pairs = [(c.name, "vectors") for c in cases() if c.name.endswith(("_base", "_native"))]
    for name, folder in sorted(pairs + [("ped_base", "ped")]):
        filename = name + ".cmd"
        current = name.rsplit("_", 1)[0] + "_p5.cmd"
        writer.writerow(compare(name, ROOT / "p4" / filename, ROOT / folder / current,
                                ROOT / folder / filename))


if __name__ == "__main__":
    main()
