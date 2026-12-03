"""课程测试 CSV 和交付包的可复跑验收。"""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .common import atomic_write, sha256
from .data import image_paths, read_csv

TEST_IMAGES = 2625
MODEL_SIZE_LIMIT = 200_000_000
PLACEHOLDER_GROUP = "PENDING_CANVAS_ID"
SUBMISSION_FILES = (
    "test_predictions.csv", "report.pdf", "model/final_model.pt", "model/README.md",
    "code/README.md", "code/requirements.txt", "code/train_and_predict.py",
    "code/configs/baseline.yaml", "code/configs/retrieval.yaml", "code/analysis/compare_validation.py",
    "code/captioning/__init__.py", "code/captioning/checkpoint.py", "code/captioning/common.py",
    "code/captioning/data.py", "code/captioning/decoding.py", "code/captioning/evaluation.py",
    "code/captioning/model.py", "code/captioning/retrieval.py", "code/captioning/retrieval_checks.py",
    "code/captioning/submission.py", "code/captioning/training.py", "code/captioning/validation.py",
    "code/captioning/vision.py",
)


def test_image_ids(root):
    directory = Path(root).resolve() / "Test"
    ids = image_paths(directory).keys()
    if len(ids) != TEST_IMAGES:
        raise ValueError(f"{directory} 包含 {len(ids)} 个图片 ID，课程要求 {TEST_IMAGES} 个")
    return ids


def validate_test_predictions(root, path):
    expected = test_image_ids(root)
    path = Path(path).resolve()
    predictions = read_csv(path, "image_id")
    missing = sorted(expected - predictions.keys())
    extra = sorted(predictions.keys() - expected)
    if missing or extra:
        raise ValueError(f"测试预测缺少 {len(missing)} 个 ID {missing[:5]}，额外 {len(extra)} 个 ID {extra[:5]}")
    return {"path": str(path), "sha256": sha256(path), "count": len(predictions), "encoding": "UTF-8",
            "columns": ["image_id", "description"], "missing_ids": 0, "extra_ids": 0,
            "duplicate_ids": 0, "blank_descriptions": 0}


def group_folder(group_id):
    if group_id != PLACEHOLDER_GROUP and re.fullmatch(r"[0-9]+", group_id) is None:
        raise ValueError(f"组号必须是 Canvas 数字组号或占位值 {PLACEHOLDER_GROUP}")
    return f"Group_{group_id}"


def package_submission(source, group_id, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    folder = group_folder(group_id)
    if output.name != f"{folder}.zip":
        raise ValueError(f"ZIP 文件名必须为 {folder}.zip")
    for relative in SUBMISSION_FILES:
        if not (source / relative).is_file():
            raise FileNotFoundError(f"交付文件缺失 {source / relative}")

    def write(path):
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for relative in SUBMISSION_FILES:
                archive.write(source / relative, f"{folder}/{relative}")

    atomic_write(output, write)
    return {"path": str(output), "sha256": sha256(output), "bytes": output.stat().st_size,
            "top_level_folder": folder, "files": len(SUBMISSION_FILES)}


def _inspect_report(path, placeholder_group):
    from pypdf import PdfReader

    with path.open("rb") as stream:
        pages = [" ".join(page.extract_text().split()) for page in PdfReader(stream).pages]
    main = " ".join(pages[:4])
    sections = ("Method", "Experimental Setup", "Results", "Analysis", "Conclusion")
    if len(pages) < 5 or any(re.search(rf"\d+\. {heading}\b", main) is None for heading in sections):
        raise ValueError("报告应有四页主文，且规定的五个章节应位于主文")
    remainder = " ".join(pages[4:])
    marker = "Contribution Statement"
    if not pages[4].startswith(marker) or marker in main or re.search(r"\bReferences\b", main):
        raise ValueError("Contribution Statement 应在四页主文之后，参考文献也应在主文之后")
    references_start = remainder.find("References", len(marker))
    if references_start < 0:
        raise ValueError("Contribution Statement 后缺少 References")
    if not placeholder_group and ("[GROUP MEMBER NAMES]" in main or "[STUDENT IDS]" in main
                                  or not remainder[len(marker):references_start].strip()):
        raise ValueError("正式组号对应的报告必须填写作者、学号和贡献声明")
    return {"total_pages": len(pages), "main_pages": 4, "contribution_page": 5,
            "references_follow_contribution": True, "main_sections": list(sections)}


def validate_submission(root, group_id, path, expected_model_sha=None, extract_to=None):
    path = Path(path).resolve()
    folder = group_folder(group_id)
    if path.name != f"{folder}.zip":
        raise ValueError(f"ZIP 文件名必须为 {folder}.zip")

    def inspect(directory):
        with ZipFile(path) as archive:
            expected = {f"{folder}/{relative}" for relative in SUBMISSION_FILES}
            files = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
            directories = {parent.as_posix() + "/" for name in expected for parent in Path(name).parents if parent != Path(".")}
            extras = [entry.filename for entry in archive.infolist() if entry.is_dir() and entry.filename not in directories]
            if set(files) != expected or len(files) != len(expected) or extras:
                raise ValueError(f"ZIP 结构无效，缺少 {sorted(expected - set(files))}，额外 {sorted(set(files) - expected) + extras}")
            if any(entry.is_dir() and entry.file_size for entry in archive.infolist()):
                raise ValueError("ZIP 目录条目带有文件内容")
            model_entry = archive.getinfo(f"{folder}/model/final_model.pt")
            if not 0 < model_entry.file_size < MODEL_SIZE_LIMIT:
                raise ValueError(f"模型未压缩大小 {model_entry.file_size} 字节超出要求")
            archive.extractall(directory)

        extracted = Path(directory) / folder
        model = extracted / "model/final_model.pt"
        checksum = sha256(model)
        if expected_model_sha is not None and checksum.lower() != expected_model_sha.lower():
            raise ValueError(f"解包模型 SHA-256 为 {checksum}，预期为 {expected_model_sha}")
        predictions = validate_test_predictions(root, extracted / "test_predictions.csv")
        report = _inspect_report(extracted / "report.pdf", group_id == PLACEHOLDER_GROUP)
        return {"passed": True, "zip_path": str(path), "zip_sha256": sha256(path), "zip_bytes": path.stat().st_size,
                "top_level_folder": folder, "files": sorted(files), "placeholder_group": group_id == PLACEHOLDER_GROUP,
                "model": {"bytes": model.stat().st_size, "sha256": checksum}, "predictions": predictions, "report": report}

    if extract_to is not None:
        extract_to = Path(extract_to).resolve()
        extract_to.mkdir(parents=True, exist_ok=False)
        return inspect(extract_to)
    with TemporaryDirectory(prefix="aiaa2205-package-") as directory:
        return inspect(directory)
