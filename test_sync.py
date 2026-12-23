import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

import paper
import shortlist
import sync


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clone with an old and a new version of a.py, and an empty Drive folder."""
    clone, drive = tmp_path / "clone", tmp_path / "drive"
    clone.mkdir(), drive.mkdir()
    monkeypatch.setattr(sync, "CLONE", clone)
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                                    cwd=clone, check=True, capture_output=True)
    git("init", "-q")
    for text in ("old\n", "new\n"):
        (clone / "a.py").write_text(text)
        git("add", "."), git("commit", "-qm", text.strip())
    return clone, drive


def test_pull_replaces_old_code_and_backs_up_only_real_edits(repo, capsys):
    _, drive = repo
    (drive / "a.py").write_text("old\n")
    sync.pull(drive)
    assert (drive / "a.py").read_text() == "new\n" and not (drive / "my_edits").exists()
    (drive / "a.py").write_text("mine\n")
    sync.pull(drive)
    assert (drive / "a.py").read_text() == "new\n"
    assert [f.read_text() for f in (drive / "my_edits").rglob("a.py")] == ["mine\n"]


def test_push_never_sends_an_old_copy_back(repo, capsys):
    _, drive = repo
    (drive / "a.py").write_text("old\n")
    sync.push(drive, "x")
    assert "Nothing to send" in capsys.readouterr().out
    (drive / "a.py").write_text("mine\n")
    assert sync.edited(drive) == ["a.py"]


def test_saved_board_keeps_long_names_hours_and_matches_without_a_book_price(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "DATA_DIR", tmp_path)
    ko = lambda h: (datetime.now(timezone.utc) + timedelta(hours=h)).isoformat()
    row = {"league": "IDN", "home": "Persatuan Sepakbola Indonesia Jakarta", "away": "Bali United"}
    paper.write_slate([
        {**row, "kickoff_utc": ko(3), "odds_h": 1.5, "odds_d": 4.2, "odds_a": 6.0},
        {**row, "home": "No Dafabet", "kickoff_utc": ko(4), "p_h": 0.5, "p_d": 0.25, "p_a": 0.25},
        {**row, "home": "No odds", "kickoff_utc": ko(4)},
        {**row, "home": "Too late", "kickoff_utc": ko(30), "odds_h": 1.5, "odds_d": 4.2, "odds_a": 6.0}])
    a, b = shortlist.saved_fixtures(24)
    assert a["home"] == row["home"] and a["h"] == 1.5
    assert (b["h"], b["d"]) == (2.0, 4.0) and "NO BOOK PRICE" in b["extra"]


def test_notebook_has_no_outputs_and_no_odds_key():
    nb = json.loads((sync.Path(__file__).parent / "AI_DAFA.ipynb").read_text(encoding="utf-8"))
    assert not any(c.get("outputs") for c in nb["cells"])
    assert "ODDS_API_KEY" not in json.dumps(nb)
