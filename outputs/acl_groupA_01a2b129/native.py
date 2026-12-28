"""Audit source transcriptions in both native training formats before allocating folds."""
import contextlib
import hashlib
import os
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import subprocess

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path[:0] = [str(D.parent/"external_comparison_v1"), str(D.parent/"initial_protocol_b1")]
sys.path.insert(0,str(ROOT/".local-tools/olimpic-icdar24"));from app.linearization.Linearizer import Linearizer
from score import kern_events, xml_events, lmx_to_xml

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")

def main():
    rows = json.loads((D/"train.json").read_bytes())
    labels = D/"labels"
    labels.mkdir(exist_ok=True)
    report = []
    digests = defaultdict(list)
    for row in rows:
        image = cv2.imread(str(ROOT/row["image"]), 0)
        assert image is not None
        digest = hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
        digests[digest].append(row["id"])
        if row["split"] == "test":
            continue
        ref = ROOT/row["reference"]
        xml = ref.read_text(encoding="utf-8-sig")
        tree = ET.fromstring(xml)
        parts = tree.findall("part")
        gold = xml_events(tree)[0]
        audit = dict(id=row["id"], domain=row["dataset"], parts=len(parts), reference=gold.total())
        for name in ("kern","lmx"):
            try:
                if name == "kern":
                    run = subprocess.run([sys.executable, str(D.parent/"five_domain_transfer/xml_to_kern.py"), str(ref)], capture_output=True, env=dict(os.environ,PYTHONUTF8="1"), timeout=30)
                    if run.returncode:
                        raise ValueError(f"Verovio exit {run.returncode}")
                    text = run.stdout.decode("utf8").replace("\r\n","\n")
                    events = kern_events(text)[0]
                else:
                    if len(parts) != 1:
                        raise ValueError("Multiple musical parts in single-part LMX")
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        writer = Linearizer(errout=err)
                        writer.process_part(parts[0])
                        text = " ".join(writer.output_tokens)
                        events = xml_events(lmx_to_xml(text))[0]
                (labels/(row["id"]+"."+name)).write_text(text, encoding="utf8")
                audit[name] = dict(missing=(gold-events).total(),extra=(events-gold).total())
            except Exception as exc:
                audit[name] = dict(error=repr(exc))
        audit["exact"] = all(audit[n].get("missing")==0 and audit[n].get("extra")==0 for n in ("kern","lmx"))
        report.append(audit)
    dump(D/"source_conversion.json",report)
    dup = [v for v in digests.values() if len(v)>1]
    dump(D/"duplicate_pixels.json",dup)
    print("pixel duplicates",dup)
    for domain in sorted(set(r["domain"] for r in report)):
        sub=[r for r in report if r["domain"]==domain]
        print(domain, sum(r["exact"] for r in sub),len(sub), Counter(str(r["kern"].get("error","ok")) for r in sub), flush=True)
if __name__ == "__main__":
    main()




