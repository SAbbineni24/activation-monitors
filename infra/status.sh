#!/bin/bash
# What the GPU worker is doing: its state, and each queued task (done, running or waiting) with any errors.
python3 - "$(gcloud auth print-access-token)" "$(gcloud ai custom-jobs list --project coms4995-fme-monitors --region us-central1 --filter=displayName=worker --sort-by=~createTime --limit 1 --format='value(state)' 2>/dev/null)" <<'P'
import json, sys, urllib.parse, urllib.request
tok, state = sys.argv[1], sys.argv[2]
B = "https://storage.googleapis.com/storage/v1/b/coms4995-fme-monitors-runs/o"
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"Authorization": "Bearer " + tok}), timeout=60).read().decode(errors="replace")
names = {o["name"] for o in json.loads(get(B + "?prefix=queue/&fields=items(name)")).get("items", [])}
print("worker:", state or "none")
for n in sorted(x for x in names if x.endswith(".sh") and "-pilot-" not in x):
    log = get(f"{B}/{urllib.parse.quote(n + '.log', safe='')}?alt=media") if n + ".log" in names else ""
    code = get(f"{B}/{urllib.parse.quote(n + '.done', safe='')}?alt=media").strip() if n + ".done" in names else None
    what = "waiting" if not log and code is None else "running" if code is None else "done" if code == "0" else f"FAILED ({code})"
    lines = log.replace("\r", "\n").splitlines()
    note = [l for l in lines if l.startswith("RUN ")] or ([l for l in lines if "Error" in l][-1:] if code not in (None, "0") else [])
    print(f"{what:12} {n.split('/')[1]}", *(x[:170] for x in note[-1:]))
P
