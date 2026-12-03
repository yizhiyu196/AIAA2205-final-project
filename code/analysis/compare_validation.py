"""用同一评价器生成四组验证结果及固定样例。"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from captioning.common import load_config, runtime, sha256, write_json
from captioning.data import labels, tokenize, write_csv
from captioning.evaluation import SimilarityEvaluator, csv_predictions


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_neighbors(path, query_ids, training, k):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["source_image_id"]
            grouped[row["image_id"]].append({"source_image_id": source, "description": training[source],
                                             "rank": int(row["rank"]), "cosine": float(row["cosine"])})
    if grouped.keys() != query_ids or any([row["rank"] for row in group] != list(range(1, k + 1)) for group in grouped.values()):
        raise ValueError(f"{path} 中检索源的 ID 或排名不完整")
    return grouped


def paired_difference(left, right):
    difference = (left - right).astype(np.float64)
    rng = np.random.default_rng(2205)
    # 用验证图为重抽样单位，同时保留每张图对应的两组分数。
    samples = [difference[rng.integers(len(difference), size=len(difference))].mean() for _ in range(2000)]
    return {"mean": float(difference.mean()), "paired_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "improved": int((difference > 0).sum()), "worsened": int((difference < 0).sum()),
            "unchanged": int((difference == 0).sum())}


def compare(args):
    start = perf_counter()
    r0, g0, g1 = args.r0_run, args.g0_run, args.g1_run
    files = {"R0": r0 / "validation_predictions.csv", "G0": g0 / "validation_predictions.csv",
             "G1_on": g1 / "validation_predictions.csv", "G1_off": g1 / "validation_retrieval_off.csv"}
    captions = {name: csv_predictions(path) for name, path in files.items()}
    evaluator = SimilarityEvaluator(args.data_root, runtime(args.device))
    ids = evaluator.ids
    reference_ids = evaluator.references.keys()
    for group, predictions in captions.items():
        if predictions.keys() != reference_ids:
            raise ValueError(f"{group} 未覆盖相同的验证 ID")
    per_image = {}
    for group, predictions in captions.items():
        vectors = evaluator.encode([predictions[key] for key in ids])
        per_image[group] = np.sum(evaluator.reference_embeddings * vectors, axis=1)
    scores = {group: float(values.mean()) for group, values in per_image.items()}
    expected = {"R0": read_json(r0 / "summary.json")["score"], "G0": read_json(g0 / "summary.json")["best_validation_score"],
                "G1_on": read_json(g1 / "summary.json")["best_validation_score"],
                "G1_off": read_json(g1 / "validation_retrieval_off.json")["score"]}
    for group, score in scores.items():
        if abs(score - expected[group]) > 1e-5:
            raise ValueError(f"{group} 独立加载的 CSV 分数与记录不一致")

    training = labels(args.data_root, "training")
    retrieval_config = load_config(g1 / "config.yaml")
    token_config = retrieval_config["tokenizer"]
    retrieved = read_neighbors(g1 / "validation_neighbors.csv", reference_ids, training, retrieval_config["retrieval"]["k"])
    r0_sources = read_neighbors(r0 / "validation_predictions_sources.csv", reference_ids, training, 1)
    if any(captions["R0"][key] != r0_sources[key][0]["description"]
           or r0_sources[key][0]["source_image_id"] != retrieved[key][0]["source_image_id"] for key in ids):
        raise ValueError("R0 原始描述或 G1 Top-1 源与训练库不对应")

    excluded = sorted({row["image_id"] for group in read_json(args.duplicates)["between_splits"] for row in group["validation"]})
    if not set(excluded) <= set(ids):
        raise ValueError("跨集同图 ID 不属于验证集")
    clean = np.array([key not in excluded for key in ids])
    without_duplicates = {group: float(values[clean].mean()) for group, values in per_image.items()}
    write_csv(args.output / "per_image_similarity.csv", ["image_id", *files], (
        (key, *(f"{per_image[group][i]:.9f}" for group in files)) for i, key in enumerate(ids)))
    id_to_row = {key: index for index, key in enumerate(ids)}
    fixed = [example["image_id"] for example in read_json(g0 / "qualitative_examples.json")]
    write_json(args.output / "fixed_examples.json", [
        {"image_id": key, "reference": evaluator.references[key], "retrieval": retrieved[key],
         "predictions": {group: outputs[key] for group, outputs in captions.items()},
         "similarities": {group: float(values[id_to_row[key]]) for group, values in per_image.items()}} for key in fixed
    ])
    copies = sum(tokenize(captions["G1_on"][key], token_config) == tokenize(captions["R0"][key], token_config) for key in ids)
    result = {"count": len(ids), "scores": scores, "prediction_sha256": {group: sha256(path) for group, path in files.items()},
              "paired_differences": {"G1_on_minus_G0": paired_difference(per_image["G1_on"], per_image["G0"]),
                                     "G1_on_minus_G1_off": paired_difference(per_image["G1_on"], per_image["G1_off"])},
              "without_cross_split_duplicates": {"count": int(clean.sum()), "excluded_ids": excluded, "scores": without_duplicates},
              "g1_captions_changed_by_retrieval": sum(captions["G1_on"][key] != captions["G1_off"][key] for key in ids),
              "g1_exact_top1_token_matches": copies, "fixed_example_count": len(fixed), "seconds": perf_counter() - start}
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("AIAA2205Project"))
    parser.add_argument("--r0-run", type=Path, required=True)
    parser.add_argument("--g0-run", type=Path, required=True)
    parser.add_argument("--g1-run", type=Path, required=True)
    parser.add_argument("--duplicates", type=Path, default=Path("artifacts/audit/duplicates.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    compare(parser.parse_args())
