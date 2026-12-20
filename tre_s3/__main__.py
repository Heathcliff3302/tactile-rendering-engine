"""Run a synthetic plan outside the source tree."""
from argparse import ArgumentParser
from pathlib import Path

from tre_hold import Policy
from .plan import read, schedule, summary, external, save

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    path = external(args.plan)
    cfg = read(path)
    rows = schedule(cfg)
    policy = Policy.read(external(path.parent / cfg["policy"]))
    dest = external(args.out)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "schedule.json", rows)
    print(summary(rows), flush=True)
    if args.preflight:
        return 0
    from .run import run
    return run(cfg, policy, dest, rows)


if __name__ == "__main__":
    raise SystemExit(main())
