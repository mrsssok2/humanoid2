"""Box warm-start extraction (scripts/box_init_extract.sh TAR SHA256 BASE -> prints the checkpoint dir). Written BEFORE the
fix. Found by the run-4 CPU dry run (2026-12-06): cloud_run_walk.sh extracted every --init-tar into the same $BASE/init
and took `find | head -1`, so a box (or dry-run dir) that already held an older checkpoint (v4a 000006389760) warm-started
from THAT one instead of the uploaded run-3 000047349760 (the surgery then failed on its 86 inputs).
Spec: sha256 checked (mismatch -> exit != 0, nothing extracted); extracted into a fresh dir of its own (BASE/init/<sha>);
exactly one orbax checkpoint (_CHECKPOINT_METADATA) inside, else exit != 0; prints that checkpoint's directory."""
import hashlib
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SH = ROOT / "scripts/box_init_extract.sh"


def _ckpt_tar(tmp: Path, name: str, steps: list[str]) -> tuple[Path, str]:
    src = tmp / f"src_{name}"
    for s in steps:
        (src / s).mkdir(parents=True)
        (src / s / "_CHECKPOINT_METADATA").write_text("{}")
    tar = tmp / f"{name}.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        for s in steps:
            t.add(src / s, arcname=s)
    return tar, hashlib.sha256(tar.read_bytes()).hexdigest()


def _run(*args):
    return subprocess.run(["bash", str(SH), *map(str, args)], capture_output=True, text=True)


def test_picks_the_uploaded_checkpoint_not_an_older_one(tmp_path):
    base = tmp_path / "box"
    old, old_sha = _ckpt_tar(tmp_path, "v4a", ["000006389760"])
    new, new_sha = _ckpt_tar(tmp_path, "run3", ["000047349760"])
    r = _run(old, old_sha, base)
    assert r.returncode == 0, r.stderr
    r = _run(new, new_sha, base)
    assert r.returncode == 0, r.stderr
    got = Path(r.stdout.strip().splitlines()[-1])
    assert got.name == "000047349760" and got.is_dir() and new_sha in str(got)


def test_sha_mismatch_refused(tmp_path):
    tar, _ = _ckpt_tar(tmp_path, "x", ["000000000001"])
    r = _run(tar, "0" * 64, tmp_path / "box")
    assert r.returncode != 0 and not (tmp_path / "box" / "init").exists()


def test_more_than_one_checkpoint_refused(tmp_path):
    tar, sha = _ckpt_tar(tmp_path, "two", ["000000000001", "000000000002"])
    assert _run(tar, sha, tmp_path / "box").returncode != 0


def test_cloud_run_walk_uses_the_helper():
    sh = (ROOT / "scripts/cloud_run_walk.sh").read_text()
    assert "box_init_extract.sh" in sh and 'find "$BASE/init"' not in sh
