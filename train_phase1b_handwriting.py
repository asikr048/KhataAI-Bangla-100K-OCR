"""Phase 1B QLoRA Fine-Tuning for Qwen3.5-9B on Pure Handwritten Bangla Pages & Lines.

Fixes Phase 1A limitations:
1. Drops 98k printed single-word crops completely — trains strictly on real handwritten
   full pages, paragraphs, and multi-word line crops (PATRA, BanglaWriting, Bongabdo,
   LekhaSet, BNHTRd). Never touches aiTrainingData (kept strictly for held-out testing).
2. Raises page resolution to --max-page-edge 1024 so Bangla diacritics stay sharp.
3. Attaches LoRA to BOTH Vision (ViT blocks + merger) and Language (Attention + Gated
   DeltaNet + MLP) linear layers while safely excluding Conv3d (patch_embed.proj).
4. Runs 2-GPU DDP via `torchrun` on Kaggle T4 x2 with hardware float16 and checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import jiwer
import pandas as pd
import torch
from PIL import Image, ImageFile
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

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


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(msg: str) -> None:
    if is_main_process():
        print(msg, flush=True)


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


def collect_banglawriting_and_bongabdo(input_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for txt_path in input_root.rglob("*.txt"):
        if "annotations" not in str(txt_path.parent).lower():
            continue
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
                "kind": "page",
                "image_path": str(img_path),
                "crop_box": None,
                "text": text,
                "prompt": PAGE_PROMPT,
            }
        )
    log(f"[Dataset] BanglaWriting + Bongabdo pages: {len(records)}")
    return records


def collect_patra_pages(input_root: Path) -> list[dict[str, Any]]:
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
                        "kind": "page",
                        "image_path": str(img_path),
                        "crop_box": None,
                        "text": text,
                        "prompt": PAGE_PROMPT,
                    }
                )
    log(f"[Dataset] PATRA pages: {len(records)}")
    return records


def collect_bnhtrd_pages_and_lines(input_root: Path, max_lines: int = 2500) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
                        if line_img.exists() and len(lines_out) < max_lines:
                            lines_out.append(
                                {
                                    "source": "bnhtrd_line",
                                    "kind": "line",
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
                                    "kind": "page",
                                    "image_path": str(page_img),
                                    "crop_box": None,
                                    "text": full_txt,
                                    "prompt": PAGE_PROMPT,
                                }
                            )
        except Exception:
            continue
    log(f"[Dataset] BNHTRd pages={len(pages_out)} | lines={len(lines_out)}")
    return pages_out, lines_out


def collect_lekhaset_pages_and_lines(input_root: Path, max_lines: int = 3000) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pages_out: list[dict[str, Any]] = []
    lines_out: list[dict[str, Any]] = []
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
                        "kind": "line",
                        "image_path": str(img_path),
                        "crop_box": [lx1, ly1, lx2, ly2],
                        "text": ln_text,
                        "prompt": LINE_PROMPT,
                    }
                )

        full_text = "\n".join(page_lines).strip()
        if len(full_text) >= 15:
            pages_out.append(
                {
                    "source": "lekhaset_page",
                    "kind": "page",
                    "image_path": str(img_path),
                    "crop_box": None,
                    "text": full_text,
                    "prompt": PAGE_PROMPT,
                }
            )
    log(f"[Dataset] LekhaSet pages={len(pages_out)} | lines={len(lines_out)}")
    return pages_out, lines_out


def build_or_load_manifest(input_root: Path, manifest_dir: Path, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_p = manifest_dir / "train_manifest.jsonl"
    val_p = manifest_dir / "val_manifest.jsonl"
    if train_p.exists() and val_p.exists():
        train_recs = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l]
        val_recs = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l]
        return train_recs, val_recs

    pages = collect_banglawriting_and_bongabdo(input_root)
    pages.extend(collect_patra_pages(input_root))
    bn_pages, bn_lines = collect_bnhtrd_pages_and_lines(input_root, max_lines=2500)
    lk_pages, lk_lines = collect_lekhaset_pages_and_lines(input_root, max_lines=3000)
    pages.extend(bn_pages)
    pages.extend(lk_pages)
    lines = bn_lines + lk_lines

    rng = random.Random(seed)
    rng.shuffle(pages)
    rng.shuffle(lines)

    # Hold out 120 real handwritten pages + 80 lines for CER/WER validation.
    val_pages = pages[:120]
    train_pages = pages[120:]
    val_lines = lines[:80]
    train_lines = lines[80:]

    # Up-weight full pages 2x relative to line crops so page layout dominates.
    train_recs = (train_pages * 2) + train_lines
    val_recs = val_pages + val_lines
    rng.shuffle(train_recs)

    if not train_recs:
        raise RuntimeError(f"No handwritten Bangla pages/lines found under {input_root}")

    if is_main_process():
        manifest_dir.mkdir(parents=True, exist_ok=True)
        train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs), encoding="utf-8")
        val_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs), encoding="utf-8")
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    log(f"[Manifest] Train={len(train_recs)} (pages_2x={len(train_pages)*2}, lines={len(train_lines)}) | Val={len(val_recs)}")
    return train_recs, val_recs


class HandwrittenBanglaDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], max_page_edge: int = 1024, max_line_edge: int = 768):
        self.records = records
        self.max_page_edge = max_page_edge
        self.max_line_edge = max_line_edge
        self._cache: dict[str, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _open_image(self, path: str, crop_box: list[int] | None, is_page: bool) -> Image.Image:
        if crop_box is not None:
            if path not in self._cache:
                if len(self._cache) > 8:
                    self._cache.clear()
                with Image.open(path) as im:
                    self._cache[path] = im.convert("RGB")
            base = self._cache[path]
            x1, y1, x2, y2 = crop_box
            w_b, h_b = base.size
            img = base.crop((max(0, x1), max(0, y1), min(w_b, x2), min(h_b, y2)))
        else:
            with Image.open(path) as im:
                img = im.convert("RGB")

        max_edge = self.max_page_edge if is_page else self.max_line_edge
        w, h = img.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.LANCZOS)
        return img

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        is_page = rec.get("kind") == "page"
        try:
            img = self._open_image(rec["image_path"], rec.get("crop_box"), is_page=is_page)
        except Exception:
            img = Image.new("RGB", (64, 64), color=(255, 255, 255))
        return {"image": img, "prompt": rec["prompt"], "text": rec["text"]}


def apply_chat_template_safe(processor: Any, messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    try:
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


@dataclass
class VisionOCRCollator:
    processor: Any
    max_seq_length: int = 1536

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [f["image"] for f in features]
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        for f in features:
            u = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f["prompt"]}]}
            a = {"role": "assistant", "content": [{"type": "text", "text": f["text"]}]}
            full_texts.append(apply_chat_template_safe(self.processor, [u, a], add_generation_prompt=False))
            prompt_texts.append(apply_chat_template_safe(self.processor, [u], add_generation_prompt=True))

        self.processor.tokenizer.padding_side = "right"
        batch = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        orig_len = batch["input_ids"].shape[1]
        if orig_len > self.max_seq_length:
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == orig_len:
                    batch[k] = v[:, : self.max_seq_length]

        labels = batch["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        for i, (p_txt, img) in enumerate(zip(prompt_texts, images)):
            p_out = self.processor(text=[p_txt], images=[img], padding=False, return_tensors="pt")
            p_len = min(p_out["input_ids"].shape[1], labels.shape[1])
            labels[i, :p_len] = -100
        if pad_id is not None:
            labels[batch["input_ids"] == pad_id] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def find_lora_linear_targets(model: torch.nn.Module, min_vis_block: int = 23) -> tuple[list[str], int, int]:
    """Return nn.Linear names for top ViT blocks + merger and all language_model linear layers.

    Keeping early ViT blocks (0..min_vis_block-1) frozen avoids storing 27 layers of
    high-res 1024px ViT activations on 15.6 GB T4 GPUs while still adapting high-level
    handwritten stroke features and the multimodal merger.
    """
    targets: list[str] = []
    vis_cnt = 0
    lm_cnt = 0
    skip_substrings = ("patch_embed", "lm_head", "embed_tokens", "mtp")
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(s in name for s in skip_substrings):
            continue
        if "visual" in name:
            m_blk = re.search(r"blocks\.(\d+)\.", name)
            if m_blk and int(m_blk.group(1)) < min_vis_block:
                continue
            targets.append(name)
            vis_cnt += 1
        elif "language_model" in name:
            targets.append(name)
            lm_cnt += 1
    return targets, vis_cnt, lm_cnt


class WallClockStopCallback(TrainerCallback):
    def __init__(self, start_time: float, max_hours: float):
        self.start_time = start_time
        self.max_seconds = max_hours * 3600.0

    def on_step_end(self, args, state, control, **kwargs):
        if (time.monotonic() - self.start_time) >= self.max_seconds:
            control.should_save = True
            control.should_training_stop = True
        return control


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1B Vision+LLM QLoRA on pure handwritten Bangla pages.")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--output-dir", default="/kaggle/working/phase1b_handwriting_9b")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--max-page-edge", type=int, default=768)
    p.add_argument("--max-line-edge", type=int, default=512)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--max-hours", type=float, default=10.5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    start_time = time.monotonic()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    train_recs, val_recs = build_or_load_manifest(Path(args.input_root), output_dir / "manifests", args.seed)

    processor = AutoProcessor.from_pretrained(args.model_id)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head", "embed_tokens", "mtp"],
    )
    device_map: Any = {"": local_rank} if world_size > 1 else "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        dtype=compute_dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    targets, vis_cnt, lm_cnt = find_lora_linear_targets(model)
    log(f"[LoRA] Targeting {len(targets)} linear modules (vision={vis_cnt}, language={lm_cnt})")
    if vis_cnt == 0 or lm_cnt == 0:
        raise RuntimeError(f"Expected both vision and language linear targets, got vis={vis_cnt}, lm={lm_cnt}")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    if is_main_process():
        model.print_trainable_parameters()

    train_ds = HandwrittenBanglaDataset(train_recs, args.max_page_edge, args.max_line_edge)
    val_ds = HandwrittenBanglaDataset(val_recs, args.max_page_edge, args.max_line_edge)
    collator = VisionOCRCollator(processor=processor, max_seq_length=args.max_seq_length)

    targs = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[WallClockStopCallback(start_time, args.max_hours)],
    )
    trainer.train()

    if is_main_process():
        final_dir = output_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(final_dir))
        processor.save_pretrained(str(final_dir))
        log(f"[Done] Saved Phase 1B Vision+LLM LoRA adapter to {final_dir}")

        # Quick validation CER/WER check on 40 held-out handwritten pages/lines.
        eval_model = trainer.accelerator.unwrap_model(trainer.model)
        eval_model.eval()
        eval_model.config.use_cache = True
        eval_rows = []
        for idx in tqdm(range(min(40, len(val_ds))), desc="Phase1B Eval"):
            sample = val_ds[idx]
            rec = val_recs[idx]
            u = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sample["prompt"]}]}
            prompt_str = apply_chat_template_safe(processor, [u], add_generation_prompt=True)
            inp = processor(text=[prompt_str], images=[sample["image"]], return_tensors="pt").to(eval_model.device)
            with torch.inference_mode():
                out = eval_model.generate(**inp, max_new_tokens=512, do_sample=False, repetition_penalty=1.08)
            pred = processor.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            pred = re.sub(r"<think>.*?</think>", "", pred, flags=re.DOTALL).strip()
            gt_n = normalize_bangla(sample["text"], multiline=False)
            pr_n = normalize_bangla(pred, multiline=False)
            cer = jiwer.cer(gt_n, pr_n) * 100 if gt_n else 0.0
            wer = jiwer.wer(gt_n, pr_n) * 100 if gt_n else 0.0
            eval_rows.append({
                "source": rec.get("source"),
                "kind": rec.get("kind"),
                "cer_pct": round(cer, 2),
                "wer_pct": round(wer, 2),
                "gt": sample["text"],
                "pred": pred,
            })
        df = pd.DataFrame(eval_rows)
        df.to_csv(output_dir / "phase1b_eval_cer_wer.csv", index=False, encoding="utf-8-sig")
        log(f"[Eval] Mean CER={df['cer_pct'].mean():.2f}% | Mean WER={df['wer_pct'].mean():.2f}%")


if __name__ == "__main__":
    main()
