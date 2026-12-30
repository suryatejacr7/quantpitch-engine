"""Keep the Colab folder on Google Drive in step with GitHub. AI_DAFA.ipynb runs this.

  python sync.py pull DRIVE_FOLDER            newest code -> Drive; your own edits are backed up first
  python sync.py data DATA_FOLDER             newest odds and bets from quantpitch-ledger (GITHUB_PAT)
  python sync.py push DRIVE_FOLDER "message"  your edits on Drive -> a new branch, never main (GITHUB_PAT)

Run it from a full clone of quantpitch-engine: the history tells an old copy of a file from your own edit.
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

CLONE = Path(__file__).resolve().parent
ENGINE = "suryatejacr7/quantpitch-engine"
NOTEBOOK = "https://colab.research.google.com/github/suryatejacr7/quantpitch-engine/blob/main/AI_DAFA.ipynb"
LEDGER_API = "https://api.github.com/repos/suryatejacr7/quantpitch-ledger"
VERSION = ".engine_version"     # the commit the Drive folder was last filled from
IST = timezone(timedelta(hours=5, minutes=30))
OLD_AFTER_HOURS = 26     # the job runs once a day, sometimes hours late

def git(*args, ok=True):
    r = subprocess.run(["git", *args], cwd=CLONE, capture_output=True, text=True)
    if ok and r.returncode:
        raise SystemExit(f"git {args[0]} failed: {r.stderr.strip()[-300:]}")
    return r.stdout.strip() if ok else r.returncode == 0

def token():
    value = (os.environ.get("GITHUB_PAT") or "").strip()
    if not value:
        raise SystemExit("GITHUB_PAT is missing. Add it in Colab Secrets (key icon), then run the Start cell again.")
    return value

def edited(drive):
    """Tracked files on Drive whose content was never in the repository, so only you can have written it."""
    out = []
    for rel in git("ls-files").splitlines():
        f = drive / rel
        if f.exists() and not git("cat-file", "-e", git("hash-object", str(f.resolve())), ok=False):
            out.append(rel)
    return out

def pull(drive):
    mine = edited(drive)
    if mine:
        backup = drive / "my_edits" / f"{datetime.now(IST):%Y-%m-%d_%H%M%S}"
        for rel in mine:
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(drive / rel, backup / rel)
        print(f"[!] Replaced files you had edited: {', '.join(mine)}. Your versions are in {backup}")
    files = git("ls-files").splitlines()
    for rel in files:
        (drive / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CLONE / rel, drive / rel)
    (drive / VERSION).write_text(git("rev-parse", "HEAD") + "\n")
    print(f"[OK] Code is up to date ({len(files)} files, last change {git('log', '-1', '--format=%cd', '--date=format:%d %b %Y')}).")
    # An old open notebook still runs this, so it can say so itself.
    print(f"[i] No \"Today's picks\" cell below? This is an old copy of the notebook. Close it and open {NOTEBOOK}")
    print("    Never save the notebook to GitHub from Colab: an old copy replaces the newest one.")

def _ledger(path, accept="application/vnd.github+json"):
    req = urllib.request.Request(f"{LEDGER_API}/{path}", headers={
        "Authorization": f"Bearer {token()}", "Accept": accept, "User-Agent": "quantpitch-colab"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()

def edit(name, change, message):
    """Read a file in the ledger, pass its text through change() and save it. -> what went wrong, or ''"""
    for _ in range(3):          # someone else, such as the nightly job, may save at the same moment
        try:
            now = json.loads(_ledger(f"contents/{name}"))
            old = base64.b64decode(now["content"]).decode("utf-8")
            new = change(old)
            if new == old:
                return ""
            body = json.dumps({"message": message, "sha": now["sha"], "content": base64.b64encode(new.encode("utf-8")).decode()}).encode()
            req = urllib.request.Request(f"{LEDGER_API}/contents/{name}", data=body, method="PUT", headers={
                "Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json", "User-Agent": "quantpitch-colab"})
            with urllib.request.urlopen(req, timeout=20):
                return ""
        except urllib.error.HTTPError as err:
            if err.code == 409:
                continue
            return ("GITHUB_PAT can't write to quantpitch-ledger. It needs Contents: Read and write." if err.code in (401, 403, 404)
                    else f"GitHub answered {err.code}.")
        except OSError as err:
            return f"GitHub can't be reached ({type(err).__name__})."
    return "the file kept changing. Try again."

def data(folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = ("slate.csv", "ledger.csv")
    for name in names:
        (folder / name).unlink(missing_ok=True)      # never show yesterday's copy as today's
    try:
        for name in names:
            (folder / name).write_bytes(_ledger(f"contents/{name}", "application/vnd.github.raw+json"))
        for name in ("calls.csv", "bankroll.txt"):      # the scoreboard and the bankroll; the picks work without them
            (folder / name).unlink(missing_ok=True)
            try:
                (folder / name).write_bytes(_ledger(f"contents/{name}", "application/vnd.github.raw+json"))
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
        saved = json.loads(_ledger("commits?path=slate.csv&per_page=1"))[0]["commit"]["committer"]["date"]
    except urllib.error.HTTPError as err:
        why = "GITHUB_PAT is expired or can't read quantpitch-ledger" if err.code in (401, 403, 404) else "try again"
        raise SystemExit(f"GitHub answered {err.code}: {why}.")
    except OSError as err:
        raise SystemExit(f"GitHub can't be reached ({type(err).__name__}). Try again.")
    at = datetime.fromisoformat(saved.replace("Z", "+00:00"))
    age = (datetime.now(timezone.utc) - at).total_seconds() / 3600
    print(f"Odds list last changed: {at.astimezone(IST):%a %d %b %H:%M} IST ({age:.0f}h ago)")
    if age > OLD_AFTER_HOURS:
        print("[!] That is old. Check that the signals job ran: https://github.com/suryatejacr7/quantpitch-ledger/actions")

def push(drive, message):
    mine = edited(drive)
    if not mine:
        return print("[OK] Nothing to send: no file on Drive has edits of yours.")
    base = drive / VERSION
    # Start from the version you edited, so git can merge with anything newer instead of undoing it.
    git("checkout", "-q", "--detach", base.read_text().strip() if base.exists() else "HEAD")
    for rel in mine:
        shutil.copy2(drive / rel, CLONE / rel)
    test = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=CLONE, capture_output=True, text=True)
    print((test.stdout or test.stderr).strip()[-1500:])
    if test.returncode:
        raise SystemExit("Tests failed, so nothing was sent.")
    branch = f"colab/{datetime.now(IST):%Y-%m-%d-%H%M%S}"
    git("add", "--", *mine)
    git("-c", "user.name=suryatejacr7", "-c", "user.email=suryatejacr7@users.noreply.github.com",
        "commit", "-qm", message or "Edits from Colab")
    secret = token()
    r = subprocess.run(["git", "push", "-q", f"https://x-access-token:{secret}@github.com/{ENGINE}.git", f"HEAD:refs/heads/{branch}"],
                       cwd=CLONE, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("Push failed. GITHUB_PAT needs write access.\n" + r.stderr.replace(secret, "***")[-300:])
    print(f"[OK] Sent {', '.join(mine)}. Nothing is live yet. Review and merge here:\n"
          f"https://github.com/{ENGINE}/compare/main...{branch}?expand=1")

def main():
    cmd, folder, *rest = (sys.argv[1:] + ["", ""])[:max(2, len(sys.argv) - 1)]
    if cmd not in ("pull", "data", "push") or not folder:
        raise SystemExit(__doc__)
    if cmd == "data":
        return data(Path(folder))
    if not Path(folder).is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    pull(Path(folder)) if cmd == "pull" else push(Path(folder), " ".join(rest))

if __name__ == "__main__":
    main()
