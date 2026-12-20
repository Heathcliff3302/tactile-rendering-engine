"""Run one local, offline calibration phase without replacing earlier artifacts."""
import argparse
import json
from .run import assess, fit, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for name in ("fit","assess","replay"):
        sub = modes.add_parser(name)
        sub.add_argument("input",help="Plan for fitting/assessment, motion-only NPZ for replay")
        if name != "fit":
            sub.add_argument("--model",required=True)
        sub.add_argument("--out",required=True)
    opts = parser.parse_args()
    try:
        if opts.action == "fit":
            result = fit(opts.input,opts.out)
        elif opts.action == "assess":
            result = assess(opts.input,opts.model,opts.out)
        else:
            result = replay(opts.model,opts.input,opts.out)
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,allow_nan=False))


if __name__ == "__main__":
    main()
