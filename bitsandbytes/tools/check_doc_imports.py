"""Static check: every `import` line in the two QUICKSTART docs must resolve.

A guide that imports a module which no longer exists is worse than no guide: the
reader blames their own install. This walk is torch-free and needs no build, so it
can run in a docs-only job.
"""

import importlib.util
import os
import re
import sys

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(WT, "bitsandbytes", "docs_cpu")

sys.path.insert(0, os.path.join(WT, "bitsandbytes"))
sys.path.insert(0, WT)

# Names a snippet may assume exist; everything else must be a real module.
ALLOW = {
    "torch",
    "torch.nn",
    "argparse",
    "numpy",
    "os",
    "sys",
    "json",
    "time",
    "typing",
    "ctypes",
    "threading",
    "bitsandbytes",
}

LINE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\b|import\s+([\w.]+))")


def resolve(mod):
    if mod in ALLOW:
        return True, "allowlisted"
    root = mod.split(".")[0]
    if root not in ("bitsandbytes", "scripts"):
        return False, "not a repo module and not allowlisted"
    try:
        spec = importlib.util.find_spec(mod)
    except (ImportError, AttributeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if spec is None:
        return False, "module not found"
    return True, "resolved"


def main():
    bad = 0
    for name in ("QUICKSTART.md", "QUICKSTART_EN.md"):
        path = os.path.join(DOCS, name)
        print(f"== {name}")
        with open(path, encoding="utf-8") as handle:
            lines = list(handle)
        for i, line in enumerate(lines, 1):
            match = LINE.match(line)
            if not match:
                continue
            mod = match.group(1) or match.group(2)
            ok, why = resolve(mod)
            if ok:
                print(f"  ok   {i:5d}  {mod}")
            else:
                bad += 1
                print(f"  BAD  {i:5d}  {mod:44s} {why}   | {line.strip()[:70]}")
    print(f"\nunresolved: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
