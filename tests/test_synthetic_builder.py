from adapters.datasets.dummy_synthetic.builder import build
from adapters.datasets.dummy_synthetic.adapter import Adapter

def test_builder_and_adapter(tmp_path, monkeypatch):
    d = tmp_path / "ds"
    build(str(d), seed=42)
    a = Adapter()
    # monkeypatch adapter path to tmp dir
    a.base = d
    rows = list(a.load("test"))
    assert len(rows) > 0
    assert rows[0].text
    assert rows[0].label in {"spam","ham"}