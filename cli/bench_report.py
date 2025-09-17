import argparse
from core.reporting import render_markdown

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    md = render_markdown(args.run_dir)
    print(md)

if __name__ == "__main__":
    main()