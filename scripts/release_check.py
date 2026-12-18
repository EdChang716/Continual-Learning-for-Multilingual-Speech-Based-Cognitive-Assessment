"""Inspect reviewed text sources only. Never print source lines or private filenames."""

import argparse
import re
from pathlib import Path
from subprocess import check_output

ROOT = Path(__file__).resolve().parents[1]
LIST = "RELEASE_FILES"


def git(*args):
    return check_output(["git", *args], cwd=ROOT)


def reject(reason):
    raise SystemExit("Release check failed. " + reason)


def check_text(blob):
    if len(blob) > 180000 or b"\0" in blob:
        reject("Binary or oversized content.")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        reject("Non-UTF-8 content.")
    patterns = {
        "local path": r"(?i)(?:/(?:users|home|workspace|private/tmp|mnt/data)/[^\s]+|[a-z]:\\(?:users|documents)\\)",
        "cloud share": r"(?i)(?:drive|docs)\.google\.com|(?:1drv|dropbox)\.(?:ms|com)/|gdown\s",
        "secret": r"gh[pousr]_[a-zA-Z0-9]{20,}|github_pat_[\w]{18,}|sk-[A-Za-z0-9_-]{24,}|AIza[\w-]{30,}|AKIA[A-Z0-9]{16}|BEGIN [A-Z ]*PRIVATE KEY|https?://[^\s/]+:[^\s/@]+@",
        "personal email": r"[\w.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}",
        "record identifier": r"(?i)(?:Delaware|ADReSSo|Ivanova|Chou)::[a-z0-9]|[a-z0-9_-]{3,}_seg\d+\.pt",
        "exported records": r"(?im)^(?:segment_key,participant_key|dataset,sample_id,subject_id|participant_key,label,)",
        "encoded payload": r"[A-Za-z0-9+/]{180,}={0,2}",
    }
    for category, pattern in patterns.items():
        if re.search(pattern, text):
            reject(f"Possible {category}. Review the candidate locally.")


def manifest():
    entries = (ROOT / LIST).read_text().splitlines()
    if sorted(set(entries)) != entries or LIST not in entries:
        reject("Manifest must be unique, sorted and include itself.")
    for name in entries:
        if not re.fullmatch(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+", name) or ".." in name:
            reject("Unsafe allowlist entry.")
        if name not in {
            LIST,
            ".gitignore",
            "requirements-tested.txt",
            "pyproject.toml",
            ".github/workflows/cpu.yml",
        } and not (
            name.endswith(".py")
            and name.startswith(("scripts/", "src/speechci/", "tests/", "configs/"))
            or name.endswith(".json")
            and name.startswith("configs/")
            or name.endswith(".md")
            and (name == "README.md" or name.startswith("docs/"))
        ):
            reject("Unexpected file type.")
    return set(entries)


def worktree(allowed):
    for name in sorted(allowed):
        p = ROOT / name
        if p.is_symlink() or not p.is_file() or p.resolve() != p:
            reject("Missing or linked source.")
        check_text(p.read_bytes())


def tree(revision, allowed, seen, exact):
    entries = git("ls-tree", "-rz", revision).split(b"\0")
    names = set()
    for entry in filter(None, entries):
        meta, name = entry.split(b"\t", 1)
        mode, kind, sha = meta.split()
        if mode not in (b"100644", b"100755") or kind != b"blob" or name.decode() not in allowed:
            reject("Unreviewed path or Git object.")
        names.add(name.decode())
        if sha not in seen:
            check_text(git("cat-file", "blob", sha.decode()))
            seen.add(sha)
    if exact and names != allowed:
        reject("The final tree does not match RELEASE_FILES.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--staged", action="store_true", help="Check the index, allowing partial commits"
    )
    p.add_argument("--head", action="store_true", help="Require the complete tracked source tree")
    p.add_argument(
        "--history", action="store_true", help="Scan every reachable version and commit message"
    )
    a = p.parse_args()
    allowed = manifest()
    worktree(allowed)
    seen = set()
    if a.staged:
        tree(git("write-tree").strip().decode(), allowed, seen, False)
    if a.head or a.history:
        tree("HEAD", allowed, seen, True)
    if a.history:
        for revision in git("rev-list", "--all").decode().splitlines():
            tree(revision, allowed, seen, False)
            check_text(git("show", "-s", "--format=%B", revision))
    print(f"Release check passed for {len(allowed)} listed sources and {len(seen)} Git blobs.")


if __name__ == "__main__":
    main()
