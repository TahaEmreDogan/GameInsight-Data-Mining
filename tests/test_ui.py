from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_navigation(tmp_path, monkeypatch):
    app = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(tmp_path)
    test = AppTest.from_file(str(app)).run()
    assert not test.exception
    assert test.info
