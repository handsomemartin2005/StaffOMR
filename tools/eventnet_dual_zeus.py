"""Replay existing public Zeus-GrandStaff readouts on the missing systems only.

Use .local-tools/zeus-venv/Scripts/python.exe. No training or model download.
"""
from pathlib import Path
from acl_zeus import D, ROOT, OL, M, tf, z, argparse, np, load, save, sha, validate
from eventnet_dual_panels import BASE, CASES, SEED, SPEC, rows


def main():
    public = D / "zeus" / OL
    initial = load(public / "protocol.json")
    model_path = ROOT / ".local-tools/external-comparison-models" / initial["source"]
    assert initial["protocol"] == sha(D / "manifest.json")
    assert initial["upstream"] == sha(ROOT / ".local-tools/olimpic-icdar24/zeus/zeus.py")
    assert initial["model"] == sha(model_path / "weights.h5")
    assert initial["tags"] == sha(model_path / "tags.txt")
    assert initial["version"] == tf.__version__
    subset = [r for r in rows() if r["panel"] not in ("main", "extra")]
    assert len(subset) == 1384
    out = BASE / "zeus"
    sources = {"zero": public / "zero", "five": public / f"{SEED}_5",
               "fifty": D / "ol_adapt_v2/zeus720" / str(SEED)}
    cfg = dict(panels=sha(SPEC), runner=sha(Path(__file__)), model=initial["model"],
               model_options=sha(model_path / "options.json"), version=tf.__version__,
               weights={name:sha(path / "readout.npz") for name, path in sources.items()})
    path = out / "protocol.json"
    if path.exists():
        assert cfg == load(path)
    else:
        save(path, cfg)
    args = z.parser.parse_args([], namespace=argparse.Namespace(**load(model_path / "options.json")))
    args.load = str(model_path)
    args.batch_size = 1
    assert args.max_predict_length == initial["max_predict_length"] == 700
    tags = z.LMXDataset.from_tags(str(model_path / "tags.txt"))
    tf.keras.utils.set_random_seed(77141)  # Initialization in acl_zeus; weights overwritten below.
    model = z.Model(args, tags)
    model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(
        tf.ones([1, args.height, 128, 1]), ragged_rank=2)), 1)
    model.built = True
    model.load_weights(str(model_path / "weights.h5"))
    proj = model._target_output_layer
    weights = {}
    for name, source in sources.items():
        k, steps = CASES[name]
        meta = load(source / "result.json")
        assert meta["support"] == sum(M["supports"][OL][str(SEED)][:k], [])
        assert meta.get("steps", meta.get("updates")) == steps
        assert meta["weights"] == cfg["weights"][name]
        with np.load(source / "readout.npz") as w:
            weights[name] = list(w.values())
    assert all(np.array_equal(a, b) for a, b in zip(proj.get_weights(), weights["zero"]))

    def encode(r):
        validate(r)
        im = tf.io.decode_image((ROOT / r["image"]).read_bytes(), channels=1, expand_animations=False)
        im = tf.image.resize(tf.image.convert_image_dtype(im, tf.float32),
                             [args.height, args.max_width or tf.int32.max],
                             preserve_aspect_ratio=True, antialias=True)
        gap = args.height - int(im.shape[0])
        if gap:
            im = tf.pad(im, [[gap//2, gap-gap//2], [0, 0], [0, 0]], constant_values=1.)
        return model.encoder(tf.ragged.stack([im]), training=False)

    def decode(mem):
        idx = model.decoder_inference(mem, args.max_predict_length)[0].numpy() - 1
        assert (idx >= 0).all()
        return " ".join(tags.tags[t] for t in idx)

    # Confirm that these readouts and the current decoder match the old panel.
    sample = M["tests"][OL][0]
    test = encode(M["rows"][sample])
    for name, folder in sources.items():
        proj.set_weights(weights[name])
        old = load(folder / ("main.json" if name == "fifty" else "predictions.json"))
        assert decode(test) == old[sample]
    hashes = {}
    for n in range(0, len(subset), 32):
        batch = subset[n:n+32]
        path = out / f"block_{n:04d}.json"
        if not path.exists():
            bank = [(r["id"], encode(r)) for r in batch]
            result = {}
            for name in sources:
                proj.set_weights(weights[name])
                result[name] = {i:decode(v) for i, v in bank}
            save(path, result)
        block = load(path)
        assert set(block) == set(sources)
        assert all(list(b) == [r["id"] for r in batch] for b in block.values())
        hashes[path.name] = sha(path)
        print("Zeus, all three settings", n + len(batch), "/", len(subset), flush=True)
    save(out / "complete.json", dict(protocol=sha(out / "protocol.json"), hashes=hashes))


if __name__ == "__main__":
    main()
