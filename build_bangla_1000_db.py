"""Build a clean, well-organized 1,000-image Bangla handwritten transcription database
from verified human-annotated full-page datasets (BanglaWriting, Bongabdo, PATRA/CSAI-HCR).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import unicodedata
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PAGE_PROMPT = (
    "এই হাতে লেখা বাংলা লেখাটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "কোনো ব্যাখ্যা বা অতিরিক্ত মন্তব্য দেবেন না, শুধুমাত্র প্রতিলিপি দিন।"
)


def normalize_bangla_multiline(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u200b\u200c\u200d]", "", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def index_images_by_stem(root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMAGE_EXTS:
                stem = os.path.splitext(fn)[0].lower()
                mapping[stem] = Path(dirpath) / fn
    return mapping


def collect_source_pairs(ds_root: Path, source_name: str) -> list[dict]:
    if not ds_root.exists():
        return []
    stem_to_img = index_images_by_stem(ds_root)
    pairs: list[dict] = []
    for txt_path in ds_root.rglob("*.txt"):
        if "annotations" not in str(txt_path.parent).lower():
            continue
        img_path = stem_to_img.get(txt_path.stem.lower())
        if img_path is None:
            continue
        text = normalize_bangla_multiline(txt_path.read_text(encoding="utf-8", errors="ignore"))
        if len(text) < 15 or not re.search(r"[\u0980-\u09FF]", text):
            continue
        pairs.append(
            {
                "source": source_name,
                "orig_stem": txt_path.stem,
                "src_image": img_path,
                "text": text,
            }
        )
    return pairs


def collect_patra_pairs(ds_root: Path) -> list[dict]:
    """Collect PATRA (csai-hcr) pairs using Image_to_Text_Mapping.csv."""
    mapping_csv = next(ds_root.rglob("Image_to_Text_Mapping.csv"), None)
    if mapping_csv is None:
        return []
    base_dir = mapping_csv.parent
    ann_dir = base_dir / "Annotations"
    img_dir = base_dir / "Images"

    clean_pairs: list[dict] = []
    altered_pairs: list[dict] = []
    with open(mapping_csv, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            img_name = (row.get("Image") or "").strip()
            txt_name = (row.get("Text") or "").strip()
            remarks = (row.get("Remarks") or "").strip()
            img_path = img_dir / img_name
            txt_path = ann_dir / txt_name
            if not img_path.exists() or not txt_path.exists():
                continue
            text = normalize_bangla_multiline(txt_path.read_text(encoding="utf-8", errors="ignore"))
            if len(text) < 15 or not re.search(r"[\u0980-\u09FF]", text):
                continue
            rec = {
                "source": "patra_csai_hcr",
                "orig_stem": img_path.stem,
                "src_image": img_path,
                "text": text,
            }
            if remarks:
                altered_pairs.append(rec)
            else:
                clean_pairs.append(rec)
    return clean_pairs + altered_pairs


def save_resized_jpeg(src_path: Path, dst_path: Path, max_edge: int) -> tuple[int, int]:
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst_path, format="JPEG", quality=92)
        return rgb.size


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize 1,000 handwritten Bangla image-transcript pairs.")
    parser.add_argument(
        "--raw-root",
        default=r"C:\Users\asikr\.gemini\antigravity\brain\282746b7-b9a5-4d42-a6df-c4111bd8df48\scratch\raw_handwritten",
    )
    parser.add_argument("--out-dir", default="bangla_handwritten_1000_db")
    parser.add_argument("--target-count", type=int, default=1000)
    parser.add_argument("--val-count", type=int, default=100)
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)

    bw = collect_source_pairs(raw_root / "banglawriting", "banglawriting")
    bg = collect_source_pairs(raw_root / "bongabdo", "bongabdo")
    patra = collect_patra_pairs(raw_root / "csai_hcr")

    print(f"Found pairs -> BanglaWriting: {len(bw)} | Bongabdo: {len(bg)} | PATRA: {len(patra)}")

    rng = random.Random(args.seed)
    rng.shuffle(bw)
    rng.shuffle(bg)
    # Keep non-altered PATRA pages first, shuffled within each group.
    rng.shuffle(patra)

    # Include all BanglaWriting & Bongabdo first for writer diversity, then fill up to target_count from PATRA.
    selected = list(bw) + list(bg)
    need = max(0, args.target_count - len(selected))
    selected.extend(patra[:need])
    selected = selected[: args.target_count]

    if not selected:
        raise RuntimeError(f"No valid image-transcript pairs found under {raw_root}")

    if out_dir.exists():
        shutil.rmtree(out_dir)

    rng.shuffle(selected)
    val_n = min(args.val_count, max(1, len(selected) // 10))
    val_items = selected[:val_n]
    train_items = selected[val_n:]

    for sub in ("images/train", "images/val", "transcripts/train", "transcripts/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    meta_rows = []
    splits = [("train", train_items), ("val", val_items)]
    for split_name, items in splits:
        jsonl_lines = []
        for idx, item in enumerate(items, start=1):
            sample_id = f"{split_name}_{idx:04d}_{item['source']}"
            rel_img = f"images/{split_name}/{sample_id}.jpg"
            rel_txt = f"transcripts/{split_name}/{sample_id}.txt"
            try:
                w, h = save_resized_jpeg(item["src_image"], out_dir / rel_img, args.max_edge)
            except Exception as exc:
                print(f"Skipping corrupt image {item['src_image']}: {exc}")
                continue
            (out_dir / rel_txt).write_text(item["text"], encoding="utf-8")

            rec = {
                "id": sample_id,
                "split": split_name,
                "source": item["source"],
                "image_path": rel_img,
                "transcript_path": rel_txt,
                "width": w,
                "height": h,
                "char_count": len(item["text"]),
                "word_count": len(item["text"].split()),
                "prompt": PAGE_PROMPT,
                "text": item["text"],
            }
            jsonl_lines.append(json.dumps(rec, ensure_ascii=False))
            meta_rows.append(rec)

        (out_dir / f"{split_name}.jsonl").write_text("\n".join(jsonl_lines), encoding="utf-8")

    with open(out_dir / "metadata.csv", "w", encoding="utf-8-sig", newline="") as fh:
        fieldnames = [
            "id",
            "split",
            "source",
            "image_path",
            "transcript_path",
            "width",
            "height",
            "char_count",
            "word_count",
            "text",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in meta_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # Write clean README summarizing database structure and counts.
    by_src: dict[str, int] = {}
    for r in meta_rows:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    readme = [
        "# Bangla Handwritten Transcription Database (1,000 Pages)",
        "",
        f"- **Total organized samples:** {len(meta_rows)}",
        f"- **Train / Val split:** {sum(1 for r in meta_rows if r['split'] == 'train')} / {sum(1 for r in meta_rows if r['split'] == 'val')}",
        "- **Sources:**",
    ]
    for src_name, cnt in sorted(by_src.items()):
        readme.append(f"  - `{src_name}`: {cnt} full handwritten pages")
    readme.extend(
        [
            "",
            "## Folder Layout",
            "- `images/train/`, `images/val/` — crisp RGB JPEGs (longest edge <= 1280 px)",
            "- `transcripts/train/`, `transcripts/val/` — UTF-8 NFKC-normalized verbatim Bangla transcriptions",
            "- `train.jsonl`, `val.jsonl` — ready for VLM fine-tuning (`image_path`, `prompt`, `text`)",
            "- `metadata.csv` — full index with character/word counts and split labels",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Built {out_dir} with {len(meta_rows)} samples -> {by_src}")


if __name__ == "__main__":
    main()
