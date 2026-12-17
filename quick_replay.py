"""Small five-schema execution example using independent supplied banks."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from rl import Config, self_test
from run_study import SCHEMAS, run_setting

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaigns', type=int, default=20)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'quick')
    args = parser.parse_args()
    if args.campaigns < 2:
        parser.error('use at least two campaigns')
    print(self_test(), flush=True)
    tasks = [f'{schema}_000' for schema in SCHEMAS]
    run_setting(args.output, tasks, Config(), args.campaigns)
    print(f'Results: {args.output.resolve()}')

if __name__ == '__main__':
    main()
