import argparse
from core.engine import run_once

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_cfg", default="configs/runs/local-stub-fast.yaml")
    ap.add_argument("--bench_cfg", default="bench.yaml")
    args = ap.parse_args()
    run_dir = run_once(args.run_cfg, args.bench_cfg)
    print(run_dir)

if __name__ == "__main__":
    main()