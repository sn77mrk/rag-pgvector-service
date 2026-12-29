"""Fill a running service with 1,229 Python standard-library docstrings (no packages needed).   python3 scripts/load_demo.py [http://localhost:8000 [how many]]"""
import json
import sys
import urllib.request
import uuid
from pathlib import Path

base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
rows = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "data" / "stdlib_docstrings.jsonl").read_text().splitlines()]
rows = rows[: int(sys.argv[2])] if len(sys.argv) > 2 else rows
for n, row in enumerate(rows, 1):
    edge = uuid.uuid4().hex
    body = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{row["id"]}.md"\r\nContent-Type: text/markdown\r\n\r\n'
            f'# {row["id"]}\n\n{row["text"]}\n\r\n--{edge}--\r\n').encode()
    req = urllib.request.Request(f"{base}/documents", body, {"Content-Type": f"multipart/form-data; boundary={edge}"})
    urllib.request.urlopen(req).close()
    if n % 200 == 0 or n == len(rows):
        print(f"{n} / {len(rows)} documents", flush=True)
