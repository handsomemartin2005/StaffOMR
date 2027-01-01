# Divisi

Divisi recognizes printed music using separate pitch and duration encoders, an event interaction module and a visual memory for clefs and key signatures. This release contains source code, tests and frozen input specifications. The commands below generate checkpoints, predictions and metrics locally.

## Setup

Use Python 3.12. The training and inference code uses CUDA. The reference environment uses PyTorch 2.11 with CUDA 12.8. Run the following commands from the repository root. The checks run offline after dependency installation.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python tools/train_divisi.py --check
python -m pytest -p no:cacheprovider -q tests tools
```

Use the default Hugging Face cache for `facebook/dinov2-small`. The encoder reads a local snapshot at `~/.cache/huggingface/hub/models--facebook--dinov2-small/snapshots/`. The registered `model.safetensors` SHA-256 is `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.

## Prepare the printed-score inputs

Acquire the corpora from their original distributors. The relative paths, file hashes and system IDs for each fold are in `outputs/acl_transfer/manifest.json`. Use the entries under `rows` to stage each image and MusicXML pair. Each fold uses the 480 training systems in `folds[target].train["480"]`, the corresponding source validation set, the ordered support groups in `outputs/acl_budget_01a2b129/plan.json` and the systems in `tests[target]`.

- OLiMPiC synthetic v1.0 uses `.local-tools/olimpic-1.0-synthetic/`, including `samples.train.txt` and the `samples/` tree.
- GrandStaff-LMX uses the registered excerpts in `data/ijcv_samples/`. Each excerpt is one system.
- DoReMi uses `data/external/doremi-v1/DoReMi_v1.zip` for native coordinates and the registered images and references under `outputs/doremi_expanded/`.
- Koželuh uses the registered system crops and MusicXML files in `outputs/five_domain_transfer/kozeluh/` and the test paths in the manifest.

Run the cache builder for each desired target. It checks the input and staff-array hashes. For OLiMPiC it also prepares the full registered support pool used by the rest alignment procedure. Set `MUSESCORE_BIN` to the MuseScore 4 executable if installed outside the default Windows location.

```sh
python outputs/five_domain_transfer/prepare_staff.py --target OLiMPiC
python outputs/five_domain_transfer/prepare_staff.py --target DoReMi
python outputs/five_domain_transfer/prepare_staff.py --target Kozeluh
python tools/eventnet_source_rests.py
python tools/eventnet_rest_support.py
```

The last two commands recover training rest locations for the OLiMPiC target. DoReMi and Koželuh use the original labels.

## Train and score

```sh
python tools/train_divisi.py --target OLiMPiC
python tools/train_divisi.py --target OLiMPiC --arm grammar
python tools/train_divisi.py --target DoReMi
python tools/train_divisi.py --target Kozeluh
```

The default arm is Divisi (`dual`). The CNN control is `grammar`. Each run selects the detection threshold on source validation at step 1,200 and adapts for 120 updates with six target tiles and 18 source tiles per batch. The fixed evaluation uses four views at zero shots and one view after five-page adaptation. DoReMi retains source header memory. The other two targets use support memory after adaptation.

Find `selected.pt`, `fixed_predictions.json` and `fixed_scores.json` under `outputs/acl_transfer/eventnet_dual/fixed_runs/<target>/<seed>_480/<arm>/` in the `source` and `mixed5` subdirectories. Each score file reports the target separately over its ten fixed pages. The scorer groups systems by original page and counts Koželuh's shared page reference once. The base panel is pinned by `outputs/ten_per_dataset/manifest.json`.

After the OLiMPiC dual run, supply one system image and a new output directory for local inference.

```sh
python tools/eventnet_predict_dual.py system.png --out local_prediction --pages 5 --views 1
```

## MSU-Bench

Place the four Parquet files from `Krinos/MSU-Bench` revision `46a26a8628ecfa8e8d5693992cee205cbf48da48` under `outputs/divisi_msu_bench/data/` using the relative paths in `tools/divisi_msu_bench/files.json`. The preparation code verifies the files, renders 99 measures and prepares 104 questions. The fixed panel has 11 questions on ten pages. Five separate support pages supply 24 systems.

```sh
python tools/divisi_msu_bench/prepare.py --data outputs/divisi_msu_bench/data --out outputs/divisi_msu_bench/work
python tools/divisi_msu_bench/plan_a_inputs.py
python tools/divisi_msu_bench/prepare_plan_a_support.py
```

For event-based QA, first build the OLiMPiC fold caches above. MSU adaptation starts from the original source labels. Run both source arms before adapting them.

```sh
python tools/train_divisi.py --msu-source --arm dual
python tools/train_divisi.py --msu-source --arm grammar
python tools/divisi_msu_bench/run_plan_a_adapt.py
python tools/divisi_msu_bench/qa.py outputs/divisi_msu_bench/plan_a/inference_divisi_5shot_vsm1/events.jsonl --mode system --work outputs/divisi_msu_bench/work --prefix divisi5
python tools/divisi_msu_bench/score.py divisi5.rule.jsonl --work outputs/divisi_msu_bench/work
python tools/divisi_msu_bench/score.py divisi5.rule.jsonl --work outputs/divisi_msu_bench/work --ids outputs/divisi_msu_bench/main10_ids.txt
```

For the CNN comparison use `inference_grammar_5shot_vsm1` and a separate prefix. For the zero-shot comparison use `tools/divisi_msu_bench/infer_events.py --arm dual --views 1` with a fresh `--out` directory. The same `qa.py` command converts its `events.jsonl`.

To construct Chat Completions requests offline, run the following command on an event prompt file or use `image.jsonl` and `question_only.jsonl` in `outputs/divisi_msu_bench/plan_a/prompts/`.

```sh
python tools/divisi_msu_bench/requests_jsonl.py divisi5.prompts.jsonl requests.jsonl
```

Each line contains a question ID and a request body. Use your inference provider to run each body, store the first complete answer per ID as a JSON object with `id` and `answer` on each line, and pass the resulting file to `score.py`. Missing answers count as errors.

## Code map

- `tools/eventnet_dual.py`, `tools/staff_query_model.py` and `tools/divisi_smax.py` implement the model, training losses and retrieval.
- `tools/acl_transfer.py` and `tools/eventnet_source_replay.py` implement source training, adaptation and event scoring.
- `tools/gradient_probe.py` uses the two fixed OLiMPiC runs for attribution. `tools/eval_visual_interventions.py` and `tools/divisi_note_occlusion.py` implement the visual interventions.
- The experiment-specific drivers under `tools/` and `outputs/` retain their original relative imports and intermediate-file checks. Additional ablations and external comparisons require their own upstream model files and run records. LMX conversion uses the OLiMPiC ICDAR 2024 tools under `.local-tools/olimpic-icdar24/`. Zeus, SMT, TrOMR and detector comparisons use their respective upstream implementations and environments.
