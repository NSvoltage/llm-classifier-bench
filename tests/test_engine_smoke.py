from cli.bench_run import main as run_main
import subprocess, sys, os, glob

def test_smoke_run(tmp_path, monkeypatch):
    # run the dataset builder first
    subprocess.check_call([sys.executable, "-m", "cli.build_dataset", "--out", "adapters/datasets/dummy_synthetic"])
    # run the bench
    out = subprocess.check_output([sys.executable, "-m", "cli.bench_run"]).decode()
    run_dir = out.strip()
    assert os.path.isdir(run_dir)
    assert os.path.isfile(os.path.join(run_dir, "metrics.json"))