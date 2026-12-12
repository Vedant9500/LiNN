"""Test a frozen champion against its ancestor on new paired openings."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from evolve import HERE, book, tournament
from verify import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--holdout", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if min(args.workers, args.holdout) < 1 or args.budget < 0:
        p.error("positive counts and nonnegative budget required")
    args.run = args.run.resolve()
    source = json.loads((args.run / "config.json").read_text())
    args.base = Path(source["base"])
    args.base_sha256 = source["base_sha256"]
    args.generations = args.openings = 0
    args.transfer = args.budget
    subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", HERE / "target"],
                   cwd=HERE, check=True)
    if hashlib.sha256(args.base.read_bytes()).hexdigest() != args.base_sha256:
        p.error("ancestor checksum changed")
    final = args.run / "champion.bin"
    args.final_sha256 = hashlib.sha256(final.read_bytes()).hexdigest()
    exclude = {r["hash"] for r in json.loads((args.run / "book.json").read_text())}
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    lines = book(args, args.holdout, exclude)
    (args.out / "book.json").write_text(json.dumps(lines, indent=2))
    tournament(args, f"test-{args.budget}", [args.base, final], ["ancestor", "final"],
               lines, args.budget)
    verify(args.out)


if __name__ == "__main__":
    main()
