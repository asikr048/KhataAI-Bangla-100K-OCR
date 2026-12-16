"""Build the KhataAI-Bangla-100K Multi-Granularity Handwritten & OCR Journal Dataset.

Combines verified public Bangla datasets across four granularities:
  1. Full handwritten pages & paragraphs (PATRA/CSAI-HCR, BanglaWriting, Bongabdo, LekhaSet)
  2. Real handwritten multi-word lines (cropped from LekhaSet LabelMe line clusters)
  3. Real handwritten single words (BanglaWriting_words + LekhaSet word boxes)
  4. Large-scale printed/rendered Bangla words (Bengali OCR Dataset 1M)

Outputs:
  <out-dir>/
    images/{train,val,test}/...jpg
    train.jsonl, val.jsonl, test.jsonl
    metadata.csv
    dataset_stats.json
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
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PAGE_PROMPT = (
    "এই হাতে লেখা বাংলা লেখাটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "কোনো ব্যাখ্যা বা অতিরিক্ত মন্তব্য দেবেন না, শুধুমাত্র প্রতিলিপি দিন।"
)
LINE_PROMPT = (
    "এই হাতে লেখা বাংলা লাইনটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "শুধুমাত্র লাইনটি লিখুন।"
)
WORD_PROMPT = (
    "এই ছবিতে থাকা বাংলা শব্দটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "শুধুমাত্র শব্দটি দিন।"
)


def normalize_bangla(text: str, multiline: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u200b\u200c\u200d]", "", text)
    if multiline:
        lines = [" ".join(ln.split()) for ln in text.splitlines()]
        lines = [ln for ln in lines if ln]
        return "\n".join(lines).strip()
    return " ".join(text.split()).strip()


def fast_scan_files(root: Path, exts: set[str] | None = None) -> list[Path]:
    found: list[Path] = []
    stack = [str(root)]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        if exts is None or os.path.splitext(entry.name)[1].lower() in exts:
                            found.append(Path(entry.path))
        except OSError:
            continue
    return found


def find_dataset_roots(input_root: Path) -> list[Path]:
    """Return enclosing dataset roots regardless of Kaggle flat or nested mount paths."""
    roots: list[Path] = []
    for p in input_root.iterdir():
        if not p.is_dir():
            continue
        if p.name.lower() == "datasets":
            for owner in p.iterdir():
                if owner.is_dir():
                    for ds in owner.iterdir():
                        if ds.is_dir():
                            roots.append(ds)
        else:
            roots.append(p)
    return roots


def collect_page_annotations(input_root: Path) -> list[dict[str, Any]]:
    """Collect full-page handwritten scripts from BanglaWriting and Bongabdo."""
    records: list[dict[str, Any]] = []
    for txt_path in input_root.rglob("*.txt"):
        if "annotations" not in str(txt_path.parent).lower():
            continue
        # Skip PATRA (27 shared annotations mapped via Image_to_Text_Mapping.csv).
        if "hcr_fp" in str(txt_path).lower():
            continue
        ds_root = txt_path.parent.parent
        stem_map = {p.stem.lower(): p for p in fast_scan_files(ds_root, IMAGE_EXTS)}
        img_path = stem_map.get(txt_path.stem.lower())
        if img_path is None:
            continue
        text = normalize_bangla(txt_path.read_text(encoding="utf-8", errors="ignore"), multiline=True)
        if len(text) < 15 or not re.search(r"[\u0980-\u09FF]", text):
            continue
        src = "bongabdo" if "bongabdo" in str(ds_root).lower() else "banglawriting"
        records.append(
            {
                "source": src,
                "granularity": "page",
                "image_path": str(img_path),
                "crop_box": None,
                "text": text,
                "prompt": PAGE_PROMPT,
            }
        )
    return records


def collect_patra_pages(input_root: Path) -> list[dict[str, Any]]:
    """Collect PATRA (csai-hcr) pages mapped via Image_to_Text_Mapping.csv."""
    records: list[dict[str, Any]] = []
    for mapping_csv in input_root.rglob("Image_to_Text_Mapping.csv"):
        base_dir = mapping_csv.parent
        ann_dir = base_dir / "Annotations"
        img_dir = base_dir / "Images"
        with open(mapping_csv, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                img_path = img_dir / (row.get("Image") or "").strip()
                txt_path = ann_dir / (row.get("Text") or "").strip()
                if not img_path.exists() or not txt_path.exists():
                    continue
                text = normalize_bangla(txt_path.read_text(encoding="utf-8", errors="ignore"), multiline=True)
                if len(text) < 15 or not re.search(r"[\u0980-\u09FF]", text):
                    continue
                records.append(
                    {
                        "source": "patra_csai_hcr",
                        "granularity": "page",
                        "image_path": str(img_path),
                        "crop_box": None,
                        "text": text,
                        "prompt": PAGE_PROMPT,
                    }
                )
    return records


def collect_lekhaset_multi_granularity(
    input_root: Path,
    max_lines: int = 5000,
    max_words: int = 25000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract paragraph pages, clustered line crops, and word crops from LekhaSet."""
    pages: list[dict[str, Any]] = []
    lines_out: list[dict[str, Any]] = []
    words_out: list[dict[str, Any]] = []

    for json_path in input_root.rglob("*.json"):
        if "paragraph annotations" not in str(json_path).lower():
            continue
        ds_root = json_path.parent.parent
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "shapes" not in data:
            continue
        img_rel = data.get("imagePath") or f"{json_path.stem}.jpg"
        candidates = [
            ds_root / "Paragraph Images" / Path(img_rel).name,
            ds_root / "Paragraph Images" / f"{json_path.stem}.jpg",
            ds_root / "Paragraph Images" / f"{json_path.stem}.png",
        ]
        img_path = next((c for c in candidates if c.exists()), None)
        if img_path is None:
            continue

        boxes: list[tuple[float, float, float, float, float, str]] = []
        for sh in data.get("shapes", []):
            lbl = normalize_bangla(str(sh.get("label", "")))
            pts = sh.get("points") or []
            if not lbl or not pts or not re.search(r"[\u0980-\u09FF]", lbl):
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            boxes.append((0.5 * (y1 + y2), x1, y1, x2, y2, lbl))
            if len(words_out) < max_words:
                words_out.append(
                    {
                        "source": "lekhaset_word",
                        "granularity": "handwritten_word",
                        "image_path": str(img_path),
                        "crop_box": (int(max(0, x1 - 4)), int(max(0, y1 - 4)), int(x2 + 4), int(y2 + 4)),
                        "text": lbl,
                        "prompt": WORD_PROMPT,
                    }
                )

        if not boxes:
            continue
        boxes.sort(key=lambda b: (b[0], b[1]))
        med_h = sorted(b[4] - b[2] for b in boxes)[len(boxes) // 2]
        tol = max(12.0, 0.6 * med_h)

        clustered: list[list[tuple[float, float, float, float, float, str]]] = []
        line_ys: list[float] = []
        for b in boxes:
            if not clustered or abs(b[0] - line_ys[-1]) > tol:
                clustered.append([b])
                line_ys.append(b[0])
            else:
                clustered[-1].append(b)
                line_ys[-1] = 0.7 * line_ys[-1] + 0.3 * b[0]

        page_lines = []
        for ln in clustered:
            ln.sort(key=lambda b: b[1])
            ln_text = " ".join(b[5] for b in ln).strip()
            if not ln_text:
                continue
            page_lines.append(ln_text)
            if len(ln) >= 2 and len(lines_out) < max_lines:
                lx1 = int(max(0, min(b[1] for b in ln) - 8))
                ly1 = int(max(0, min(b[2] for b in ln) - 8))
                lx2 = int(max(b[3] for b in ln) + 8)
                ly2 = int(max(b[4] for b in ln) + 8)
                lines_out.append(
                    {
                        "source": "lekhaset_line",
                        "granularity": "handwritten_line",
                        "image_path": str(img_path),
                        "crop_box": (lx1, ly1, lx2, ly2),
                        "text": ln_text,
                        "prompt": LINE_PROMPT,
                    }
                )

        full_text = "\n".join(page_lines).strip()
        if len(full_text) >= 15:
            pages.append(
                {
                    "source": "lekhaset_page",
                    "granularity": "page",
                    "image_path": str(img_path),
                    "crop_box": None,
                    "text": full_text,
                    "prompt": PAGE_PROMPT,
                }
            )
    return pages, lines_out, words_out


def collect_banglawriting_words(input_root: Path, max_words: int = 25000) -> list[dict[str, Any]]:
    """Collect real handwritten word images + .txt labels from BanglaWriting_words."""
    records: list[dict[str, Any]] = []
    for ds in find_dataset_roots(input_root):
        if "word" not in ds.name.lower() or "banglawriting" not in ds.name.lower():
            continue
        files = fast_scan_files(ds)
        txt_by_stem = {p.stem.lower(): p for p in files if p.suffix.lower() == ".txt"}
        for p in files:
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            txt_p = txt_by_stem.get(p.stem.lower())
            if txt_p is None:
                continue
            lbl = normalize_bangla(txt_p.read_text(encoding="utf-8", errors="ignore"))
            if not lbl or not re.search(r"[\u0980-\u09FF]", lbl):
                continue
            records.append(
                {
                    "source": "banglawriting_word",
                    "granularity": "handwritten_word",
                    "image_path": str(p),
                    "crop_box": None,
                    "text": lbl,
                    "prompt": WORD_PROMPT,
                }
            )
            if len(records) >= max_words:
                return records
    return records


def collect_bnhtrd_pages_and_lines(input_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect CC-BY 4.0 full handwritten pages and line crops from BNHTRd (.xlsx word sheets)."""
    pages_out: list[dict[str, Any]] = []
    lines_out: list[dict[str, Any]] = []
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

    for xlsx_path in input_root.rglob("*.xlsx"):
        if "bnhtrd" not in str(xlsx_path).lower():
            continue
        writer_dir = xlsx_path.parent
        try:
            with zipfile.ZipFile(xlsx_path, "r") as zf:
                ss: list[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    ss = ["".join(si.itertext()) for si in ss_root]

                sheet_names = sorted(n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
                for sname in sheet_names:
                    sh = ET.fromstring(zf.read(sname))
                    # Group words by (page_key, line_key) using row IDs like "1_1_2_1".
                    line_words: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
                    for row in sh.findall(".//s:row", ns):
                        vals: list[str] = []
                        for c in row.findall("s:c", ns):
                            t = c.attrib.get("t")
                            v = c.find("s:v", ns)
                            if v is not None:
                                vals.append(ss[int(v.text)] if t == "s" else (v.text or ""))
                        if len(vals) < 2:
                            continue
                        parts = vals[0].strip().split("_")
                        if len(parts) < 4 or not all(p.isdigit() for p in parts[:4]):
                            continue
                        page_key = f"{parts[0]}_{parts[1]}"
                        line_key = f"{page_key}_{parts[2]}"
                        word_idx = int(parts[3])
                        word_txt = normalize_bangla(vals[1])
                        if word_txt:
                            line_words[(page_key, line_key)].append((word_idx, word_txt))

                    page_lines: dict[str, list[tuple[int, str]]] = defaultdict(list)
                    for (page_key, line_key), wlist in line_words.items():
                        wlist.sort(key=lambda x: x[0])
                        line_txt = " ".join(w for _, w in wlist).strip()
                        if not line_txt or not re.search(r"[\u0980-\u09FF]", line_txt):
                            continue
                        line_num = int(line_key.rsplit("_", 1)[-1])
                        page_lines[page_key].append((line_num, line_txt))

                        line_img = writer_dir / "Lines" / page_key / f"{line_key}.jpg"
                        if line_img.exists():
                            lines_out.append(
                                {
                                    "source": "bnhtrd_line",
                                    "granularity": "handwritten_line",
                                    "image_path": str(line_img),
                                    "crop_box": None,
                                    "text": line_txt,
                                    "prompt": LINE_PROMPT,
                                }
                            )

                    for page_key, llist in page_lines.items():
                        llist.sort(key=lambda x: x[0])
                        full_txt = "\n".join(lt for _, lt in llist).strip()
                        page_img = writer_dir / f"{page_key}.jpg"
                        if page_img.exists() and len(full_txt) >= 15:
                            pages_out.append(
                                {
                                    "source": "bnhtrd_page",
                                    "granularity": "page",
                                    "image_path": str(page_img),
                                    "crop_box": None,
                                    "text": full_txt,
                                    "prompt": PAGE_PROMPT,
                                }
                            )
        except Exception:
            continue
    return pages_out, lines_out


def collect_ocr_1m_words(input_root: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    """Sample diverse Bangla OCR words from Bengali OCR Dataset 1M (`<id>_<word>.jpg`)."""
    candidates: list[Path] = []
    for root, dirs, _ in os.walk(input_root):
        for d in dirs:
            dl = d.lower()
            if dl == "data_10m" or "bengali-ocr-dataset-1m" in dl:
                candidates.extend(fast_scan_files(Path(root) / d, IMAGE_EXTS))

    rng = random.Random(seed)
    rng.shuffle(candidates)

    records: list[dict[str, Any]] = []
    for p in candidates:
        if "_" not in p.stem:
            continue
        lbl = normalize_bangla(p.stem.split("_", 1)[1])
        if not lbl or not re.search(r"[\u0980-\u09FF]", lbl):
            continue
        records.append(
            {
                "source": "bengali_ocr_1m",
                "granularity": "ocr_word",
                "image_path": str(p),
                "crop_box": None,
                "text": lbl,
                "prompt": WORD_PROMPT,
            }
        )
        if len(records) >= limit:
            break
    return records


def materialize_image(
    rec: dict[str, Any],
    dst_path: Path,
    max_page_edge: int,
    max_word_edge: int,
    image_cache: dict[str, Image.Image],
) -> tuple[int, int]:
    src = rec["image_path"]
    crop_box = rec.get("crop_box")
    gran = rec["granularity"]

    if crop_box is not None:
        if src not in image_cache:
            if len(image_cache) > 16:
                image_cache.clear()
            with Image.open(src) as im:
                image_cache[src] = im.convert("RGB")
        base_img = image_cache[src]
        x1, y1, x2, y2 = crop_box
        w_b, h_b = base_img.size
        img = base_img.crop((max(0, x1), max(0, y1), min(w_b, x2), min(h_b, y2)))
    else:
        with Image.open(src) as im:
            img = im.convert("RGB")

    max_edge = max_page_edge if gran in ("page", "handwritten_line") else max_word_edge
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    if scale < 1.0:
        img = img.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.LANCZOS)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_path, format="JPEG", quality=90)
    return img.size


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100K+ multi-granularity Bangla OCR journal dataset.")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--out-dir", default="/kaggle/working/khataai_bangla_100k_db")
    parser.add_argument("--target-total", type=int, default=105_000)
    parser.add_argument("--max-page-edge", type=int, default=1024)
    parser.add_argument("--max-word-edge", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifests-only", action="store_true", help="Write JSONL/CSV without copying/cropping JPEGs.")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = collect_page_annotations(input_root) + collect_patra_pages(input_root)
    bn_pages, bn_lines = collect_bnhtrd_pages_and_lines(input_root)
    pages.extend(bn_pages)
    lk_pages, lk_lines, lk_words = collect_lekhaset_multi_granularity(input_root)
    pages.extend(lk_pages)
    all_lines = bn_lines + lk_lines
    bw_words = collect_banglawriting_words(input_root)
    hw_words = lk_words + bw_words

    handwritten_total = len(pages) + len(all_lines) + len(hw_words)
    need_ocr = max(0, args.target_total - handwritten_total)
    ocr_words = collect_ocr_1m_words(input_root, limit=need_ocr, seed=args.seed)

    all_records = pages + all_lines + hw_words + ocr_words
    rng = random.Random(args.seed)
    rng.shuffle(all_records)

    n = len(all_records)
    n_test = min(2500, max(100, int(0.025 * n)))
    n_val = min(2500, max(100, int(0.025 * n)))
    splits = {
        "test": all_records[:n_test],
        "val": all_records[n_test : n_test + n_val],
        "train": all_records[n_test + n_val :],
    }

    img_cache: dict[str, Image.Image] = {}
    meta_rows: list[dict[str, Any]] = []
    src_counts: Counter = Counter()
    gran_counts: Counter = Counter()

    for split_name, items in splits.items():
        jl_lines: list[str] = []
        for idx, rec in enumerate(items, start=1):
            sid = f"{split_name}_{idx:06d}_{rec['source']}"
            rel_img = f"images/{split_name}/{sid}.jpg"
            if args.manifests_only:
                w, h = 0, 0
                img_ref = rec["image_path"]
            else:
                try:
                    w, h = materialize_image(
                        rec, out_dir / rel_img, args.max_page_edge, args.max_word_edge, img_cache
                    )
                except Exception:
                    continue
                img_ref = rel_img

            row = {
                "id": sid,
                "split": split_name,
                "source": rec["source"],
                "granularity": rec["granularity"],
                "image_path": img_ref,
                "width": w,
                "height": h,
                "char_count": len(rec["text"]),
                "word_count": len(rec["text"].split()),
                "prompt": rec["prompt"],
                "text": rec["text"],
            }
            jl_lines.append(json.dumps(row, ensure_ascii=False))
            meta_rows.append(row)
            src_counts[rec["source"]] += 1
            gran_counts[rec["granularity"]] += 1

        (out_dir / f"{split_name}.jsonl").write_text("\n".join(jl_lines), encoding="utf-8")

    with open(out_dir / "metadata.csv", "w", encoding="utf-8-sig", newline="") as fh:
        cols = ["id", "split", "source", "granularity", "image_path", "width", "height", "char_count", "word_count", "text"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in meta_rows:
            w.writerow({c: r[c] for c in cols})

    stats = {
        "total_images": len(meta_rows),
        "splits": {k: sum(1 for r in meta_rows if r["split"] == k) for k in ("train", "val", "test")},
        "by_granularity": dict(gran_counts),
        "by_source": dict(src_counts),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
