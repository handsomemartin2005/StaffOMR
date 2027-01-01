"""Build local Chat Completions payloads from the answer-free MSU prompts."""
import argparse
import base64
import json
from pathlib import Path

import qa
from plan_a_inputs import WORK, sha256


SYSTEM_PROMPT = (
    "Answer the musical-score question using only the information in the user message. "
    "Return only the requested pitch, duration fraction, or NA."
)


def prepare_content(item):
    if not item.get("images"):
        return item["prompt"]
    content = [{"type": "text", "text": item["prompt"]}]
    for spec in item["images"]:
        path = WORK / spec["path"]
        if not path.resolve().is_relative_to(WORK) or sha256(path) != spec["sha256"]:
            raise ValueError("Visual input does not match the prepared image")
        url = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    return content


def request(item):
    body = {
        "model": "gpt-6.2-sol",
        "temperature": 0,
        "reasoning_effort": "low",
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prepare_content(item)},
        ],
    }
    return {"id": item["id"], "body": body}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts = qa.unique(qa.read(args.prompts), "id")
    main = set((WORK / "main10_ids.txt").read_text(encoding="utf-8").split())
    ordered = sorted(prompts.values(), key=lambda item: item["id"] not in main)
    with args.output.open("x", encoding="utf-8") as stream:
        for item in ordered:
            stream.write(json.dumps(request(item), ensure_ascii=False) + "\n")
