"""Package KhataAI's original HSC Physics exam scripts (aiTrainingData) into an
anonymized, student-split, journal-ready multimodal benchmark dataset.

Key safeguards:
- Strips student_name and college PII; preserves only anonymized student_hash & script_id.
- Optional --anonymize-headers blurs the top printed name/batch header strip on Page 1.
- Splits strictly by script_id (student-level) into train / val / test (no student leakage).
- Exports evaluations.jsonl (506 human-graded subquestions + rubrics + questions) and
  verbatim_review_queue.csv for human-verified page-by-page transcription curation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter
from pillow_heif import register_heif_opener

register_heif_opener()

IMAGE_EXTS = {".heic", ".jpg", ".jpeg", ".png"}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u200b\u200c\u200d]", "", text)
    return text.strip()


def extract_exam_tag(p: Path | str) -> str:
    m = re.search(r"(EXAM_\d+)", str(p), flags=re.IGNORECASE)
    return m.group(1).upper() if m else ""


def build_image_index(src_root: Path) -> dict[tuple[str, str], Path]:
    index: dict[tuple[str, str], Path] = {}
    for p in (src_root / "khatas").rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            ex = extract_exam_tag(p)
            index[(ex, p.name.lower())] = p
    return index


def convert_and_optionally_blur(
    src_path: Path,
    dst_path: Path,
    max_edge: int,
    blur_top_pct: float,
) -> tuple[int, int]:
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        if blur_top_pct > 0.0:
            rw, rh = rgb.size
            box = (0, 0, rw, int(rh * blur_top_pct))
            header = rgb.crop(box).filter(ImageFilter.GaussianBlur(radius=18))
            rgb.paste(header, box)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst_path, format="JPEG", quality=92)
        return rgb.size


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anonymized KhataAI exam dataset for journal release.")
    parser.add_argument(
        "--src-root",
        default=r"D:\Ruet\Extra\Research Paper\Exam Evaluation\khata ai\aiTrainingData",
    )
    parser.add_argument("--out-dir", default="khataai_exam_journal_db")
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument(
        "--anonymize-headers",
        action="store_true",
        help="Blur top 13%% header strip on Page 1 of EXAM_002/EXAM_003 printed name forms.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = json.loads((src_root / "master_multimodal_benchmark.json").read_text(encoding="utf-8"))
    image_index = build_image_index(src_root)

    # Copy anonymized rubrics & question transcriptions.
    shutil.copytree(src_root / "rubrics", out_dir / "rubrics")
    (out_dir / "questions").mkdir(parents=True, exist_ok=True)
    for qp in (src_root / "questions").glob("EXAM_*/transcription.txt"):
        ex = extract_exam_tag(qp)
        q_out = out_dir / "questions" / ex
        q_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(qp, q_out / "transcription.txt")

    # Collect all student records and split strictly by script_id within each exam.
    rng = random.Random(args.seed)
    student_split: dict[str, str] = {}
    all_students: list[tuple[str, dict[str, Any]]] = []

    for ex in master.get("exams", []):
        ex_id = ex["exam_id"].upper()
        sts = list(ex.get("students", []))
        rng.shuffle(sts)
        n = len(sts)
        n_test = max(1, round(0.15 * n))
        n_val = max(1, round(0.15 * n))
        for idx, st in enumerate(sts):
            sid = st["script_id"]
            if idx < n_test:
                sp = "test"
            elif idx < n_test + n_val:
                sp = "val"
            else:
                sp = "train"
            student_split[sid] = sp
            all_students.append((ex_id, st))

    split_pages: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    eval_lines: list[str] = []
    review_rows: list[dict[str, Any]] = []
    stats_counter: Counter = Counter()

    for ex_id, st in all_students:
        sid = st["script_id"]
        shash = st.get("student_hash", sid)
        sp = student_split[sid]
        marks = st.get("marks_summary", {})

        for pg in st.get("pages", []):
            pnum = int(pg.get("page_number", 0))
            raw_name = Path(pg.get("image_path", "")).name.lower()
            src_img = image_index.get((ex_id, raw_name))
            if src_img is None:
                continue

            rel_img = f"images/{sp}/{sid}_p{pnum:02d}.jpg"
            blur_pct = 0.13 if (args.anonymize_headers and pnum == 1 and ex_id in ("EXAM_002", "EXAM_003")) else 0.0
            w, h = convert_and_optionally_blur(src_img, out_dir / rel_img, args.max_edge, blur_pct)

            evs = pg.get("evaluations_on_page") or []
            clean_evs = [
                {
                    "subquestion_id": e.get("subquestion_id"),
                    "max_marks": e.get("max_marks"),
                    "real_teacher_mark": e.get("real_teacher_mark"),
                    "gemini_3_8_flash_mark": e.get("gemini_3_8_flash_mark"),
                }
                for e in evs
            ]

            page_rec = {
                "id": f"{sid}_p{pnum:02d}",
                "split": sp,
                "exam_id": ex_id,
                "script_id": sid,
                "student_hash": shash,
                "page_number": pnum,
                "image_path": rel_img,
                "width": w,
                "height": h,
                "questions_on_page": pg.get("questions_on_page", []),
                "has_diagram": bool(pg.get("has_diagram", False)),
                "summary_reference": normalize_text(pg.get("transcription_markdown", "")),
                "verbatim_transcription": "",
                "evaluations": clean_evs,
                "student_marks_summary": {
                    "real_teacher_written": marks.get("real_teacher_written"),
                    "real_teacher_mcq": marks.get("real_teacher_mcq"),
                    "real_teacher_grand_total": marks.get("real_teacher_grand_total"),
                },
            }
            split_pages[sp].append(json.dumps(page_rec, ensure_ascii=False))
            stats_counter[f"pages_{sp}"] += 1
            stats_counter[f"pages_{ex_id}"] += 1

            for e in clean_evs:
                eval_rec = {
                    "id": f"{sid}_p{pnum:02d}_{e['subquestion_id']}",
                    "split": sp,
                    "exam_id": ex_id,
                    "script_id": sid,
                    "student_hash": shash,
                    "page_number": pnum,
                    "image_path": rel_img,
                    **e,
                }
                eval_lines.append(json.dumps(eval_rec, ensure_ascii=False))
                stats_counter["subquestions_total"] += 1

            review_rows.append(
                {
                    "id": page_rec["id"],
                    "split": sp,
                    "exam_id": ex_id,
                    "image_path": rel_img,
                    "summary_reference": page_rec["summary_reference"],
                    "verified_verbatim_bangla": "",
                    "reviewer_initials": "",
                }
            )

    for sp, lines in split_pages.items():
        (out_dir / f"{sp}.jsonl").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "evaluations.jsonl").write_text("\n".join(eval_lines), encoding="utf-8")

    with open(out_dir / "verbatim_review_queue.csv", "w", encoding="utf-8-sig", newline="") as fh:
        cols = ["id", "split", "exam_id", "image_path", "summary_reference", "verified_verbatim_bangla", "reviewer_initials"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(review_rows)

    stats = {
        "total_students": len(all_students),
        "student_splits": dict(Counter(student_split.values())),
        "counts": dict(stats_counter),
        "anonymized_headers": bool(args.anonymize_headers),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
