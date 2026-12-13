from __future__ import annotations

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from rebuttal_common import OUT, write_json


def fetch(item):
    name, url = item
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "OMR-rebuttal-evidence/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
        payload = {"url": url, "data": json.loads(body)}
    except Exception as error:
        payload = {"url": url, "error": repr(error)}
    write_json(OUT / ("B7" if name.startswith("github") else "A1") / f"{name}.json", payload)
    data = payload.get("data", {})
    print(name, json.dumps(payload if "error" in payload else data if "splits" in data else {"total_count": data.get("total_count"), "items": [{"name": i["full_name"], "url": i["html_url"], "description": i["description"]} for i in data.get("items", [])[:6]], "size": data.get("size")}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    tasks = []
    for short, dataset in [("polish", "antoniorv6/polish-scores"), ("debussy", "HugoSchtr/debussy-omr-system-lvl")]:
        for endpoint in ("splits", "size"):
            tasks.append((f"{short}_{endpoint}", f"https://datasets-server.huggingface.co/{endpoint}?dataset={urllib.parse.quote(dataset)}"))
    tasks.append(("github_munglinker", "https://api.github.com/search/repositories?q=munglinker"))
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch, tasks))
