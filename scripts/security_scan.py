"""Scan tracked/untracked files and all commit history for secrets and personal data."""
import re
import subprocess
import sys

PATTERNS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "github token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "cloud or api key": r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[0-9A-Za-z-]{10,})",
    "assigned secret": r"(?i)(?:password|secret|token|api_key)\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
    "email address": r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "user home path": r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/home/|/c/users/)[a-z0-9._-]+",
}
ALLOWED = {"noreply@anthropic.com", "noreply@github.com"}


def scan_text(text):
    return [(label, m.group()) for label, rx in PATTERNS.items() for m in re.finditer(rx, text)
            if m.group() not in ALLOWED]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def main():
    hits = []
    files = [f for f in git("ls-files", "-co", "--exclude-standard", "-z").split("\0") if f]
    for name in files:
        with open(name, encoding="utf-8", errors="replace") as fh:
            hits += [(name, label) for label, _ in scan_text(fh.read())]
    commits = git("rev-list", "--all").split()
    if commits:
        # Drop the +/- diff markers, which make an added decorator look like an email address.
        history = re.sub(r"(?m)^[+-]", "", git("log", "--all", "-p", "-m", "--format=%H%n%B"))
        hits += [("commit history", label) for label, _ in scan_text(history)]
        for email in set(git("log", "--all", "--format=%ae%n%ce").split()):
            if not email.endswith("@users.noreply.github.com") and email not in ALLOWED:
                hits.append(("commit metadata", "non no-reply email"))
    for where, label in hits:  # matched values are deliberately not printed
        print(f"FOUND {label} in {where}")
    print(f"Scanned {len(files)} files and {len(commits)} commits: {len(hits)} finding(s).")
    return bool(hits)


if __name__ == "__main__":
    sys.exit(main())
