"""AIAA2205 图像描述命令行工具。"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from captioning.common import load_config, runtime, write_json

BASELINE = Path(__file__).resolve().parent / "configs" / "baseline.yaml"


def parser():
    cli = argparse.ArgumentParser(description="AIAA2205 图像描述")
    commands = cli.add_subparsers(dest="command", required=True)

    def data_command(name, help_text, config=False):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data-root", type=Path, help="课程数据根目录，默认 AIAA2205Project")
        command.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
        if config:
            command.add_argument("--config", type=Path, default=BASELINE)
        return command

    audit = data_command("audit", "检查课程原始训练和验证数据", config=True)
    audit.add_argument("--output", type=Path, default=Path("artifacts/audit"))

    prepare = data_command("prepare", "生成训练和验证的冻结视觉空间特征缓存", config=True)
    prepare.add_argument("--batch-size", type=int, default=64)

    check = data_command("check", "运行 G0 或 G1 关键正确性检查", config=True)
    check.add_argument("--output", type=Path)

    overfit = data_command("overfit", "对固定小样本诊断训练与生成", config=True)
    overfit.add_argument("--num-images", type=int, default=32)
    overfit.add_argument("--steps", type=int, default=500)
    overfit.add_argument("--output", type=Path, default=Path("artifacts/audit/g0_overfit.json"))

    train = data_command("train", "训练或恢复 G0/G1，并在每轮结束后完整验证", config=True)
    train.add_argument("--run-id", required=True)
    train.add_argument("--resume", action="store_true", help="从该 run 的 last.pt 恢复")
    train.add_argument("--max-epochs", type=int, help="累计训练的轮数上限")
    train.add_argument("--max-steps", type=int, help="累计全局步数上限，允许中途保存")
    train.add_argument("--batch-size", type=int, help="须与恢复 run 的有效 batch size 一致")

    evaluate = data_command("evaluate", "按课程 notebook 评分现有 CSV、R0 或 checkpoint", config=True)
    evaluate.add_argument("--split", choices=["validation"], default="validation")
    source = evaluate.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--method", choices=["retrieval-top1"])
    evaluate.add_argument("--output", type=Path, help="保存 R0 或 checkpoint 的验证 CSV")
    evaluate.add_argument("--metrics-output", type=Path, help="保存评分及用时 JSON")
    evaluate.add_argument("--expect-score", type=float)
    evaluate.add_argument("--score-atol", type=float, default=1e-5)
    evaluate.add_argument("--batch-size", type=int, default=64)
    evaluate.add_argument("--cached-features", action="store_true", help="用 checkpoint 对应的验证特征缓存")
    evaluate.add_argument("--retrieval-mode", choices=["on", "off"], default="on", help="G1 完整验证或关闭检索消融")

    predict = data_command("predict", "仅从图片离线自由生成，不读取标签与评价器")
    prediction_source = predict.add_mutually_exclusive_group(required=True)
    prediction_source.add_argument("--images", type=Path, help="输入图片目录")
    prediction_source.add_argument("--split", choices=["validation", "test"])
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--tokens-output", type=Path)
    predict.add_argument("--batch-size", type=int, default=64)
    predict.add_argument("--expect-checkpoint-sha256", help="推理前核对锁定权重的 SHA-256")
    predict.add_argument("--metrics-output", type=Path, help="记录命令、设备、耗时和文件哈希")

    csv_check = data_command("validate-predictions", "核对测试 CSV 与课程 Test 文件名")
    csv_check.add_argument("--predictions", type=Path, required=True)
    csv_check.add_argument("--metrics-output", type=Path)

    package = commands.add_parser("package-submission", help="按课程白名单创建 ZIP")
    package.add_argument("--group-id", required=True)
    package.add_argument("--source", type=Path, default=Path.cwd())
    package.add_argument("--output", type=Path)

    submission_check = data_command("validate-submission", "解包并验收交付结构、模型、CSV 与报告")
    submission_check.add_argument("--group-id", required=True)
    submission_check.add_argument("--zip", type=Path)
    submission_check.add_argument("--extract-to", type=Path, help="保留解压副本，目录必须尚未创建")
    submission_check.add_argument("--expect-checkpoint-sha256")
    submission_check.add_argument("--metrics-output", type=Path)

    export = commands.add_parser("export", help="导出包含全部模型权重的独立 checkpoint")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)

    verify = commands.add_parser("verify-export", help="用固定验证图片比较独立 CPU 离线进程的 token")
    verify.add_argument("--checkpoint", type=Path, required=True)
    verify.add_argument("--exported", type=Path, required=True)
    verify.add_argument("--data-root", type=Path, default=Path("AIAA2205Project"))
    verify.add_argument("--output", type=Path, required=True)
    return cli


def evaluate(args, root, device, config):
    from captioning.common import sha256
    from captioning.data import write_predictions
    from captioning.decoding import generation_stats, infer_images, infer_validation_cache
    from captioning.evaluation import SimilarityEvaluator, csv_predictions

    if not args.checkpoint and (args.cached_features or args.retrieval_mode == "off"):
        raise ValueError("--cached-features 和 --retrieval-mode off 需要 --checkpoint")
    if args.method == "retrieval-top1":
        from captioning.retrieval import retrieval_baseline

        if not args.output or args.expect_score is not None:
            raise ValueError("R0 需要 --output。预期分数可用已有 CSV 模式复核")
        retrieval_baseline(root, config, device, args.output, args.metrics_output)
        return

    start = perf_counter()
    generation = {}
    if args.checkpoint:
        began = perf_counter()
        if args.cached_features:
            predictions, tokens, natural = infer_validation_cache(args.checkpoint, root, config, args.batch_size, device, args.retrieval_mode)
        else:
            predictions, tokens, natural = infer_images(args.checkpoint, root / "Validation", args.batch_size, device,
                                                       retrieval_mode=args.retrieval_mode)
        generation = {"generation_seconds": perf_counter() - began, "cached_features": args.cached_features,
                      "retrieval_mode": args.retrieval_mode, **generation_stats(predictions, tokens, natural)}
        if args.output:
            write_predictions(args.output, predictions)
            predictions = csv_predictions(args.output)
    else:
        if args.output:
            raise ValueError("已有 CSV 评分请使用 --metrics-output 保存结果")
        predictions = csv_predictions(args.predictions)
    scoring = perf_counter()
    score = SimilarityEvaluator(root, device).score(predictions)
    regressed = args.expect_score is None or abs(score - args.expect_score) <= args.score_atol
    result = {"score": score, "count": len(predictions), "device": str(device), "data_root": str(root),
              "input": str((args.checkpoint or args.predictions).resolve()),
              "input_sha256": sha256(args.checkpoint or args.predictions), "expected_score": args.expect_score,
              "absolute_tolerance": args.score_atol, "within_tolerance": regressed,
              "scoring_with_load_seconds": perf_counter() - scoring, "seconds": perf_counter() - start, **generation}
    if args.metrics_output:
        write_json(args.metrics_output, result)
    print(f"验证集 {len(predictions)} 对描述，平均余弦相似度 {score:.9f}", flush=True)
    if not regressed:
        raise ValueError(f"与保存的分数 {args.expect_score:.9f} 相差 {abs(score - args.expect_score):.9f}，容差 {args.score_atol:g}")


def main():
    args = parser().parse_args()
    command = args.command
    if command == "export":
        from captioning.checkpoint import export

        print(json.dumps(export(args.checkpoint, args.output), ensure_ascii=False))
        return
    if command == "verify-export":
        from captioning.validation import verify_export

        runtime("cpu")
        report = verify_export(args.checkpoint, args.exported, args.data_root, args.output)
        print(f"独立 CPU 进程通过，{len(report['image_ids'])} 张图 token 一致，导出 {report['export_bytes']:,} 字节")
        return
    if command == "package-submission":
        from captioning.submission import group_folder, package_submission

        output = args.output or Path("submission") / f"{group_folder(args.group_id)}.zip"
        print(json.dumps(package_submission(args.source, args.group_id, output), ensure_ascii=False))
        return

    config = load_config(args.config) if hasattr(args, "config") else None
    root = Path(args.data_root or (config or {}).get("data_root", "AIAA2205Project")).resolve()
    if command in {"validate-predictions", "validate-submission"}:
        from captioning.submission import group_folder, validate_submission, validate_test_predictions

        if command == "validate-predictions":
            result = validate_test_predictions(root, args.predictions)
        else:
            path = args.zip or Path("submission") / f"{group_folder(args.group_id)}.zip"
            result = validate_submission(root, args.group_id, path, args.expect_checkpoint_sha256, args.extract_to)
        if args.metrics_output:
            write_json(args.metrics_output, result)
        print(json.dumps(result, ensure_ascii=False))
        return
    device = runtime(args.device)
    if command == "audit":
        from captioning.common import environment
        from captioning.data import audit
        from captioning.vision import weights_file, weights_fingerprint

        audit(root, args.output, config["tokenizer"])
        env = environment(device, args.output)
        env["imagenet_weights_path"] = str(weights_file())
        try:
            env["imagenet_weights_sha256"] = weights_fingerprint(config["backbone"])
        except (OSError, ValueError) as error:
            env["imagenet_weights_error"] = str(error)
        write_json(args.output / "environment.json", env)
    elif command == "prepare":
        from captioning.vision import prepare

        prepare(root, config, device, args.batch_size)
    elif command == "check":
        if config.get("retrieval") is not None:
            from captioning.retrieval_checks import check_retrieval

            report = check_retrieval(root, config, device, args.output or Path("artifacts/audit/g1_checks.json"))
        else:
            from captioning.validation import check

            report = check(root, config, device, args.output or Path("artifacts/audit/g0_checks.json"))
        for line in report["checks"]:
            print(f"通过 {line}")
    elif command == "overfit":
        from captioning.training import overfit

        overfit(root, config, device, args.output, args.num_images, args.steps)
    elif command == "train":
        from captioning.training import train

        train(root, config, device, args.run_id, args.resume, args.max_epochs, args.max_steps, args.batch_size)
    elif command == "evaluate":
        evaluate(args, root, device, config)
    elif command == "predict":
        from captioning.common import environment, sha256
        from captioning.data import write_predictions
        from captioning.decoding import infer_images
        from captioning.submission import test_image_ids, validate_test_predictions

        start = perf_counter()
        checkpoint_sha = sha256(args.checkpoint) if args.expect_checkpoint_sha256 or args.metrics_output else None
        if args.expect_checkpoint_sha256 and checkpoint_sha != args.expect_checkpoint_sha256.lower():
            raise ValueError(f"checkpoint SHA-256 为 {checkpoint_sha}，预期为 {args.expect_checkpoint_sha256}")
        if args.split == "test":
            test_image_ids(root)
        directory = (args.images or root / ("Test" if args.split == "test" else "Validation")).resolve()
        generation_start = perf_counter()
        predictions, tokens, natural = infer_images(args.checkpoint, directory, args.batch_size, device)
        generation_seconds = perf_counter() - generation_start
        write_predictions(args.output, predictions)
        validation = validate_test_predictions(root, args.output) if args.split == "test" else None
        if args.tokens_output:
            write_json(args.tokens_output, {"pid": os.getpid(), "device": str(device), "tokens": tokens,
                                            "predictions": predictions, "natural_eos": natural})
        if args.metrics_output:
            write_json(args.metrics_output, {"split": args.split, "image_directory": str(directory),
                                            "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_sha,
                                            "output": str(args.output.resolve()), "csv_sha256": sha256(args.output),
                                            "count": len(predictions), "batch_size": args.batch_size,
                                            "generation_seconds": generation_seconds, "seconds": perf_counter() - start,
                                            "csv_validation": validation,
                                            "environment": environment(device, args.output.parent)})


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, ValueError, RuntimeError, ImportError, FloatingPointError, csv.Error) as error:
        print(f"错误 {type(error).__name__} {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
