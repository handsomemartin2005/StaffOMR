"""Score fixed MSU-Bench QA predictions with exact counts and paired deltas."""
import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from qa import read, unique


def parse(value, task):
    try:
        answer = Fraction(str(value).strip())
    except (ValueError, ZeroDivisionError):
        return None
    if task == "pitch" and (answer.denominator != 1 or not 0 <= answer <= 127):
        return None
    return str(answer)


def analyse(work, first, second=None, keep=None, song_detail=False):
    work = Path(work)
    with (work / "audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["status"] == "candidate"]

    candidate_ids = {row["id"] for row in rows}
    if keep:
        requested_ids = Path(keep).read_text(encoding="utf-8-sig").split()
        if not requested_ids or len(set(requested_ids)) != len(requested_ids):
            raise ValueError("The locked ID list must be nonempty and unique")
        if not set(requested_ids) <= candidate_ids:
            raise ValueError("The locked ID list contains non-candidate IDs")
        rows = [row for row in rows if row["id"] in set(requested_ids)]

    gold = json.loads((work / "gold_private.json").read_text(encoding="utf-8"))
    prediction_sets = [unique(read(path), "id") for path in (first, second) if path]
    for predictions in prediction_sets:
        if not set(predictions) <= candidate_ids:
            raise ValueError("Prediction file contains unknown question IDs")

    for task in ("all", "pitch", "note", "rest"):
        selected = [row for row in rows if task == "all" or row["task"] == task]
        if not selected:
            continue

        per_song = defaultdict(lambda: [[0, 0], [0, 0]])
        for row in selected:
            question_id = row["id"]
            answers = []
            for predictions in prediction_sets:
                prediction = predictions.get(question_id, {}).get("answer")
                answers.append(int(parse(prediction, row["task"]) == gold[question_id]["normalized"]))
            for index, correct in enumerate(answers):
                per_song[row["song_id"]][index][0] += correct
                per_song[row["song_id"]][index][1] += 1

        correct = [sum(values[index][0] for values in per_song.values())
                   for index in range(len(prediction_sets))]
        result = {
            "task": task,
            "n": len(selected),
            "scores": len(per_song),
            "correct": correct,
            "accuracy_pct": [round(100 * count / len(selected), 2) for count in correct],
        }
        if len(prediction_sets) == 2:
            result["delta_pp_first_minus_second"] = round(
                100 * (correct[0] - correct[1]) / len(selected), 2
            )
            song_rows = [
                {
                    "song_id": song_id,
                    "n": first_counts[1],
                    "first_correct": first_counts[0],
                    "second_correct": second_counts[0],
                    "delta_correct": first_counts[0] - second_counts[0],
                }
                for song_id, (first_counts, second_counts) in sorted(per_song.items())
            ]
            result["paired_song_counts"] = {
                "first_better": sum(row["delta_correct"] > 0 for row in song_rows),
                "tied": sum(row["delta_correct"] == 0 for row in song_rows),
                "second_better": sum(row["delta_correct"] < 0 for row in song_rows),
            }
            if song_detail:
                result["song_counts"] = song_rows
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    parser.add_argument("baseline", nargs="?")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--ids", help="Locked question IDs, one per line")
    parser.add_argument("--song-detail", action="store_true", help="Include one paired count row per score")
    args = parser.parse_args()
    for row in analyse(args.work, args.predictions, args.baseline, args.ids, args.song_detail):
        print(json.dumps(row))
