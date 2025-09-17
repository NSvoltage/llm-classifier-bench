import argparse
from adapters.datasets.dummy_synthetic.builder import build

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="adapters/datasets/dummy_synthetic")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    build(args.out, args.seed)

if __name__ == "__main__":
    main()