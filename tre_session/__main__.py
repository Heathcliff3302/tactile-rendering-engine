"""Validate local observations and align actual motion to the independent force clock."""
from argparse import ArgumentParser
import json
import sys

from . import import_session


def main(argv=None):
    parser = ArgumentParser(prog="python -m tre_session", description=__doc__)
    parser.add_argument("manifest", help="UTF-8 tre-session/1 manifest")
    parser.add_argument("--out", required=True, help="new directory outside the checkout")
    args = parser.parse_args(argv)
    try:
        report = import_session(args.manifest, args.out)
    except (ValueError, OSError, OverflowError) as error:
        print(f"tre_session: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
