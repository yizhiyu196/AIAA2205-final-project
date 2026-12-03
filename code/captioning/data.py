from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

from PIL import Image

from .common import atomic_write, fingerprint, sha256, write_json

PAD, BOS, EOS, UNK = range(4)
SPECIAL_WORDS = ["<pad>", "<bos>", "<eos>", "<unk>"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = {"training": ("Training", 12000), "validation": ("Validation", 2500)}


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    path: Path
    sha256: str


def read_csv(path, key):
    values = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != [key, "description"]:
            raise ValueError(f"{path} 必须有两列 {key},description")
        for line, row in enumerate(reader, start=2):
            if len(row) != 2 or any(not value.strip() for value in row):
                raise ValueError(f"{path} 第 {line} 行不完整或有空值")
            image, caption = row
            if image != image.strip() or "/" in image or "\\" in image:
                raise ValueError(f"{path} 第 {line} 行包含非法图片标识 {image!r}")
            image_id = Path(image).stem if key == "image_filename" else image
            if image_id in values:
                raise ValueError(f"{path} 中存在重复 ID {image_id}")
            values[image_id] = (image, caption)
    return values


def label_path(root, split):
    return Path(root) / f"{SPLITS[split][0]}_Labels.csv"


def labels(root, split, images=None):
    path = label_path(root, split)
    rows = read_csv(path, "image_filename")
    if len(rows) != SPLITS[split][1]:
        raise ValueError(f"{path} 标签数量为 {len(rows)}，应为 {SPLITS[split][1]}")
    if images is not None:
        expected = {entry.image_id: entry.path.name for entry in images}
        if {key: value[0] for key, value in rows.items()} != expected:
            missing = sorted(set(expected) - rows.keys())[:5]
            extra = sorted(rows.keys() - expected.keys())[:5]
            mismatched = [key for key in rows.keys() & expected.keys() if rows[key][0] != expected[key]][:5]
            raise ValueError(f"{path} 与图片文件不对应。缺少 {missing}，额外 {extra}，文件名不同 {mismatched}")
    return {key: value[1] for key, value in rows.items()}


def image_paths(directory):
    directory = Path(directory)
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in files:
            raise ValueError(f"{directory} 存在重复图片 ID {path.stem}")
        files[path.stem] = path
    if not files:
        raise ValueError(f"{directory} 找不到图片")
    return files


def inventory(root, split):
    directory, expected = SPLITS[split]
    paths = image_paths(Path(root) / directory)
    if len(paths) != expected:
        raise ValueError(f"{directory} 中有 {len(paths)} 张图，应为 {expected}")
    return [ImageRecord(key, path, sha256(path)) for key, path in sorted(paths.items())]


def inventory_rows(images):
    return [(item.image_id, item.path.name, item.sha256) for item in images]


def tokenize(caption, config):
    return re.findall(config["pattern"], caption.lower() if config["lowercase"] else caption)


def vocabulary(training, config):
    words = sorted({word for caption in training.values() for word in tokenize(caption, config)})
    id_to_word = SPECIAL_WORDS + words
    return {**config, "id_to_word": id_to_word, "word_to_id": dict(zip(id_to_word, range(len(id_to_word)))),
            "special_ids": {"PAD": PAD, "BOS": BOS, "EOS": EOS, "UNK": UNK}}


def encode_caption(caption, vocab):
    words = tokenize(caption, vocab)[:vocab["max_caption_tokens"] - 2]
    return [BOS, *(vocab["word_to_id"].get(word, UNK) for word in words), EOS]


def write_csv(path, header, rows):
    def write(tmp):
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    atomic_write(path, write)


def write_predictions(path, predictions):
    write_csv(path, ["image_id", "description"], predictions.items())


def audit(root, output, token_config):
    start = perf_counter()
    root, output = Path(root).resolve(), Path(output).resolve()
    print(f"审计课程数据 {root}，输出 {output}", flush=True)
    splits, references, hash_groups = {}, {}, defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        images = inventory(root, split)
        captions = labels(root, split, images)
        references[split] = captions
        modes, bad = Counter(), []
        for item in images:
            hash_groups[item.sha256][split].append(item.image_id)
            try:
                with Image.open(item.path) as image:
                    image.load()
                    modes[image.mode] += 1
                    image.convert("RGB").load()
            except (OSError, ValueError) as error:
                bad.append({"image_id": item.image_id, "error": str(error)})
        rows = inventory_rows(images)
        write_csv(output / f"{split}_images.csv", ["image_id", "image_filename", "sha256"], rows)
        lengths = Counter(len(tokenize(caption, token_config)) for caption in captions.values())
        counts = Counter(captions.values())
        token_count = sum(length * frequency for length, frequency in lengths.items())
        splits[split] = {
            "images": len(images), "labels": len(captions), "label_file_sha256": sha256(label_path(root, split)),
            "inventory_sha256": fingerprint(rows), "file_label_bijection": True,
            "decoded_rgb": len(images) - len(bad), "original_modes": dict(modes), "decode_errors": bad,
            "caption_tokens": token_count, "mean_words": token_count / len(captions),
            "min_words": min(lengths), "max_words": max(lengths), "length_counts": dict(sorted(lengths.items())),
            "captions_requiring_truncation": sum(n for length, n in lengths.items() if length + 2 > token_config["max_caption_tokens"]),
            "unique_caption_strings": len(counts), "duplicate_caption_groups": sum(n > 1 for n in counts.values()),
            "caption_examples": {"most_frequent": counts.most_common(5),
                                 "longest": sorted(captions.items(), key=lambda item: -len(tokenize(item[1], token_config)))[:3]},
        }
        print(f"{split}：{len(images)} 张图片，{len(bad)} 张解码失败", flush=True)

    same_split = {split: [] for split in SPLITS}
    cross_split = []
    for digest, groups in hash_groups.items():
        for split, ids in groups.items():
            if len(ids) > 1:
                same_split[split].append({"sha256": digest, "image_ids": ids})
        if len(groups) == 2:
            cross_split.append({"sha256": digest, **{
                split: [{"image_id": key, "description": references[split][key]} for key in ids]
                for split, ids in groups.items()
            }})
    train_words = Counter(word for caption in references["training"].values() for word in tokenize(caption, token_config))
    train_captions = set(references["training"].values())
    write_csv(output / "training_word_counts.csv", ["word", "count"], sorted(train_words.items(), key=lambda row: (-row[1], row[0])))
    write_json(output / "duplicates.json", {"within_split": same_split, "between_splits": cross_split})
    result = {
        "data_root": str(root), "splits": splits, "tokenizer": token_config,
        "training_word_types": len(train_words), "vocabulary_size": len(train_words) + len(SPECIAL_WORDS),
        "validation_captions_present_verbatim_in_training": sum(caption in train_captions for caption in references["validation"].values()),
        "validation_tokens_outside_training_vocabulary": sum(word not in train_words for caption in references["validation"].values() for word in tokenize(caption, token_config)),
        "within_split_sha256_groups": {split: len(groups) for split, groups in same_split.items()},
        "between_splits_sha256_groups": len(cross_split), "seconds": perf_counter() - start,
    }
    write_json(output / "audit.json", result)
    if any(split["decode_errors"] for split in splits.values()):
        raise ValueError(f"发现损坏图片，详见 {output / 'audit.json'}")
    return result
