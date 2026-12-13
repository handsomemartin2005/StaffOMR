"""Link original JPEGs in the local eKern release to official GrandStaff-LMX identities."""
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import pyarrow.parquet as pq
from PIL import Image

from prepare_staff_query_grandstaff import DEST, SHARED, archive_scores, work
from staff_query_data import ROOT, save


SEMITONES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
PITCH = re.compile(r"^\d+(?:%\d+)?\.*([a-gA-G]+)([#n-]*)")


def xml_signature(raw):
    pitches = []
    for note in ET.fromstring(raw).findall(".//note"):
        pitch = note.find("pitch")
        if pitch is not None and note.get("print-object") != "no":
            pitches.append(12*(int(pitch.findtext("octave"))+1) + SEMITONES[pitch.findtext("step")]
                           + int(float(pitch.findtext("alter", "0"))))
    return tuple(sorted(pitches))


def kern_signature(text):
    pitches = []
    for line in text.replace("@", "").replace("\u00b7", "").splitlines():
        if not line or line[0] in "*!=":
            continue
        for atom in line.split():
            match = PITCH.match(atom)
            if match is not None and "yy" not in atom:
                letters, accidental = match.groups()
                octave = 3+len(letters) if letters.islower() else 4-len(letters)
                pitches.append(12*(octave+1) + SEMITONES[letters[0].upper()]
                               + accidental.count("#") - accidental.count("-"))
    return tuple(sorted(pitches))


def fingerprint(image):
    gray = image.convert("L")
    return gray.size, hashlib.sha256(gray.tobytes()).digest()


def index():
    directory = ROOT / "data/ijcv_samples/grandstaff-lmx-train1000"
    known, known_names = {}, set()
    for row in json.loads((directory / "manifest.json").read_bytes()):
        identity = row["source_stem"]
        with Image.open(directory / (row["sample"]+".png")) as image:
            known[fingerprint(image)] = identity
        known_names.add(Path(identity).name)
    reference = defaultdict(list)
    digests = {}
    for identity, raw in archive_scores():
        signature = xml_signature(raw)
        if len(signature) >= 12:
            reference[Path(identity).name, signature].append(identity)
            digests[identity] = hashlib.sha256(raw).hexdigest()
    print("reference signatures", len(reference), flush=True)
    plan = json.loads((DEST / "manifest.json").read_bytes())
    excluded = set(plan["excluded_test_works"])
    heldout = {work(identity) for identity in plan["validation"]}
    official = {split: set((SHARED / f"samples.{split}.txt").read_text().split()) for split in ("train", "dev")}
    stats = Counter()
    selected, shards = {}, {}
    for path in sorted(SHARED.glob("grandstaff-ekern-*.parquet")):
        shards[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=192):
            for index_in_batch, row in enumerate(batch.to_pylist()):
                source = row["image"]
                stem = Path(source["path"]).stem
                hits = reference.get((stem, kern_signature(row["transcription"])), ())
                stats["seen"] += 1
                if stem in known_names:
                    with Image.open(io.BytesIO(source["bytes"])) as image:
                        expected = known.get(fingerprint(image))
                    if expected is not None:
                        stats["known"] += 1
                        if len(hits) == 1:
                            stats["known_unique"] += 1
                            if expected != hits[0]:
                                raise ValueError(f"Symbolic identity mismatch for {expected}: {hits[0]}")
                if len(hits) != 1:
                    continue
                stats["unique"] += 1
                identity = hits[0]
                piece = work(identity)
                if piece in excluded:
                    continue
                if identity in official["train"] and piece not in heldout:
                    stage = "train"
                elif identity in official["dev"] and piece in heldout:
                    stage = "validation"
                else:
                    continue
                selected.setdefault(identity, dict(stage=stage, identity=identity, shard=path.name,
                                                    row=offset+index_in_batch, source_sha256=digests[identity],
                                                    image_sha256=hashlib.sha256(source["bytes"]).hexdigest()))
            offset += batch.num_rows
    rows = sorted(selected.values(), key=lambda row: (row["stage"], row["identity"]))
    for stage in ("train", "validation"):
        identities = [row["identity"] for row in rows if row["stage"] == stage]
        stats[stage] = len(identities)
        stats[stage+"_works"] = len({work(identity) for identity in identities})
    target = DEST / "native_index.json"
    save(target, dict(manifest_sha256=plan["frozen_manifest_sha256"], shards=shards, stats=dict(stats), rows=rows))
    print(dict(stats), flush=True)


if __name__ == "__main__":
    index()
