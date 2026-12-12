"""Rebuild the experimental rank-two PAWN2 policy edit from frozen factors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = "a72af4ba5d2316535b8202ef6451d97b9dd3ad191f4e2c8a800062aea2f13554"
EDITED = "859fbad2f71b1fab4e8cdc5c809605d72bed5d59e145c1dda20c714ef8e3289a"
NETS = Path(__file__).resolve().parents[1] / "nets"


def apply(source, factors):
    data = bytearray(source)
    if hashlib.sha256(data).hexdigest() != BASE:
        raise ValueError("expected the original lily_v3.bin from nets/lily_v3.bin.sha256")
    # PAWN2 uses per-row INT8 for the trunk and FP32 for the policy heads.
    pos = 5

    def read_int(size=4):
        nonlocal pos
        value = int.from_bytes(data[pos:pos + size], "little")
        pos += size
        return value

    fields = {"pq.weight": "query", "pk.weight": "key"}
    for _ in range(read_int()):
        length = read_int(1)
        name = data[pos:pos + length].decode()
        pos += length
        shape = tuple(read_int() for _ in range(read_int(1)))
        count = int(np.prod(shape))
        if read_int(1):
            pos += count
            scales = read_int()
            pos += 4 * scales
            continue
        if name in fields:
            weights = np.ndarray(shape, dtype="<f4", buffer=data, offset=pos)
            delta = sum(e["amplitude"] * np.outer(e["direction"], e[fields[name]])
                        for e in factors.values())
            weights[:] = weights + delta
        pos += 4 * count
    if pos != len(data) or hashlib.sha256(data).hexdigest() != EDITED:
        raise ValueError("unexpected output hash, check the edit factors")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=NETS / "lily_v3_edit.bin")
    args = parser.parse_args()
    data = apply((NETS / "lily_v3.bin").read_bytes(),
                 json.loads((NETS / "lily_v3_edit.json").read_text()))
    with args.output.open("xb") as out:
        out.write(data)
    print(EDITED, args.output)


if __name__ == "__main__":
    main()
