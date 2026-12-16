"""Stage only hash-pinned Python packages. Never stage model tensors or a Torch build."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read(5 * 1024 * 1024)


def main():
    root = Path(__file__).resolve().parent
    for line in (root / "runtime.sha256").read_text().splitlines():
        digest, name = line.split()
        out = root / ".dl" / name
        if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == digest:
            continue
        project, version = name.removesuffix(".tar.gz").split("-")[:2]
        files = json.loads(fetch(f"https://pypi.org/pypi/{project}/{version}/json"))["urls"]
        url, = [x["url"] for x in files if x["filename"] == name and x["digests"]["sha256"] == digest
                and x["url"].startswith("https://files.pythonhosted.org/")]
        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected contents for " + name)
        out.write_bytes(data)


if __name__ == "__main__":
    main()
