from pathlib import Path
import hashlib
import json
from rapidfuzz.distance import Levenshtein

D = Path(__file__).resolve().parent
ROOT = D.parents[1]

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def score(panel, arm):
    rows = load(D / f'{panel}.json')
    distance = reference_tokens = 0
    prediction_hashes, reference_hashes = [], []
    for row in rows:
        prediction_path = D / 'raw' / arm / f"{row['id']}.json"
        reference_path = (ROOT / row['reference']).with_suffix('.lmx')
        prediction = load(prediction_path)['text'].split()
        reference = reference_path.read_text(encoding='utf-8').split()
        distance += Levenshtein.distance(prediction, reference)
        reference_tokens += len(reference)
        prediction_hashes.append(digest(prediction_path))
        reference_hashes.append(digest(reference_path))
    return dict(panel=panel, arm=arm, systems=len(rows), edit_distance=distance,
                reference_tokens=reference_tokens, ser=100 * distance / reference_tokens,
                predictions_sha256=hashlib.sha256(''.join(prediction_hashes).encode()).hexdigest(),
                references_sha256=hashlib.sha256(''.join(reference_hashes).encode()).hexdigest())

# Validate the target-sidecar tokenization against the LMX labels built by the
# matched run wherever those same source references are represented.
training = load(D / 'train.json')
validated = 0
for row in training:
    generated = D / 'labels' / f"{row['id']}.lmx"
    sidecar = (ROOT / row['reference']).with_suffix('.lmx')
    if sidecar.exists():
        assert generated.read_text(encoding='utf-8').split() == sidecar.read_text(encoding='utf-8').split(), row['id']
        validated += 1
assert validated == 174

results = [score(panel, arm) for panel in ('manifest', 'full') for arm in ('Zeus', 'Zeus5')]
assert [(r['panel'], r['arm'], r['systems'], r['reference_tokens']) for r in results] == [
    ('manifest', 'Zeus', 34, 7662), ('manifest', 'Zeus5', 34, 7662),
    ('full', 'Zeus', 1493, 405104), ('full', 'Zeus5', 1493, 405104)]
payload = dict(metric='LMX token-level Levenshtein distance / total reference LMX tokens * 100',
               protocol_sha256=digest(D / 'manifest.json'),
               tokenizer_validation=dict(training_sidecars=validated, token_sequences_identical=True),
               checkpoints={arm: digest(D / f'{arm}.h5') for arm in ('Zeus', 'Zeus5')},
               rows=results)
(D / 'ser.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
print(json.dumps(payload, indent=2))
