"""Check local links in the selected source-release Markdown documents."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOCAL_RECORDS = {"git-staging-diagnosis.md", "pipeline_reorganization_review.md"}


def documents(root):
    command = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    top = subprocess.run([*command, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve():
        result = subprocess.run(
            [*command, "ls-files", "-z", "--", "*.md"], capture_output=True, check=True
        )
        return [root / name.decode("utf-8") for name in result.stdout.split(b"\0") if name]
    return sorted(
        [
            *root.glob("*.md"),
            *(p for p in root.joinpath("docs").glob("*.md") if p.name not in LOCAL_RECORDS),
        ]
    )


def anchors(text):
    result, counts = set(), {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, re.MULTILINE):
        name = re.sub(r"[^\w -]", "", heading.lower().replace("`", ""))
        name = re.sub(r"\s+", "-", name.strip())
        number = counts.get(name, 0)
        result.add(name + (f"-{number}" if number else ""))
        counts[name] = number + 1
    result.update(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)', text))
    return result


def check(root):
    selected = documents(root)
    problems, links = [], 0
    for path in selected:
        text = path.read_text(encoding="utf-8-sig")
        text = re.sub(r"^```.*?^```[^\n]*$", "", text, flags=re.MULTILINE | re.DOTALL)
        for match in re.finditer(
            r"!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)(?:\s+[\"'][^\n]*?[\"'])?\)", text
        ):
            raw = match.group(1).strip("<>")
            parsed = urlsplit(raw)
            if parsed.scheme in ("http", "https", "mailto"):
                continue
            links += 1
            relative = unquote(parsed.path)
            target = (path.parent / relative).resolve() if relative else path.resolve()
            reason = None
            if not target.is_relative_to(root.resolve()):
                reason = "local link escapes source release"
            elif not target.exists():
                reason = "missing local target"
            elif parsed.fragment and target.suffix.lower() == ".md":
                if unquote(parsed.fragment) not in anchors(target.read_text(encoding="utf-8-sig")):
                    reason = "missing Markdown heading anchor"
            if reason:
                problems.append(
                    {"document": path.relative_to(root).as_posix(), "target": raw, "reason": reason}
                )
    return {
        "status": "FAIL" if problems else "PASS",
        "documents": len(selected),
        "local_links": links,
        "problems": problems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = check(ROOT)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
