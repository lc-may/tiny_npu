"""Check complete 8 MiB simulation dumps and summarize matched runs."""
import csv
from pathlib import Path

from compile_yolo import WORK
from decode import decode


def main():
    rows = []
    for size, alpha in ((96, .35), (224, .75), (224, 1)):
        for v in (5, 8, 11):
            name = f"v{v}_{size}_a{alpha:g}_c80.cmd"
            cmds = [WORK/f"stream{lanes}"/name for lanes in (16, 32)]
            a, b = [decode(p) for p in cmds]
            if Path(str(cmds[0])+".sdram").read_bytes() != Path(str(cmds[1])+".sdram").read_bytes():
                raise ValueError(f"{name}: different SDRAM contents")
            for key in ("clocks", "ms_at_54MHz"):
                a[key+"_16"] = a.pop(key)
                a[key+"_32"] = b.pop(key)
            a["speedup"] = round(a["clocks_16"]/a["clocks_32"], 4)
            for key in b:
                if a[key] != b[key]:
                    raise ValueError(f"{name}: {key} mismatch")
            del a["detections"]
            rows.append(a)
            print(f"PASS {name}: identical 8 MiB, {a['ms_at_54MHz_16']} / {a['ms_at_54MHz_32']} ms")
    with (WORK/"comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
