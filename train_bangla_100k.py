"""Resumable QLoRA fine-tuning of Qwen3-VL / Qwen3.5 on 100,000 (1 lakh) Bangla
transcription samples for Kaggle (1x T4, 2x T4 DDP via torchrun, or Colab A100/L4).

Key features:
- Combines real handwritten Bangla page/paragraph datasets (BanglaWriting, Bongabdo,
  LekhaSet) with samples from Bengali OCR Dataset 1M up to 100,000 total examples.
- Computes loss strictly on assistant transcription tokens (prompt masked to -100).
- Supports single-GPU and 2x T4 DDP (`torchrun --nproc_per_node=2`).
- Saves deterministic JSONL manifest + periodic checkpoints + graceful wall-clock stop
  before Kaggle's 12-hour session cutoff.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageFile
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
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

PAGE_PROMPT = (
    "এই হাতে লেখা বাংলা লেখাটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "কোনো ব্যাখ্যা বা অতিরিক্ত মন্তব্য দেবেন না, শুধুমাত্র প্রতিলিপি দিন।"
)
WORD_PROMPT = (
    "এই ছবিতে থাকা বাংলা লেখাটি হুবহু প্রতিলিপি (transcribe) করুন। "
    "শুধুমাত্র লেখাটি দিন।"
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(msg: str) -> None:
    if is_main_process():
        print(msg, flush=True)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u200b\u200c\u200d]", "", text)
    return " ".join(text.split()).strip()


def sort_labelme_shapes_to_text(shapes: list[dict[str, Any]]) -> str:
    """Reconstruct reading-order text from word-level LabelMe bounding boxes."""
    items: list[tuple[float, float, float, str]] = []
    for sh in shapes:
        label = normalize_text(str(sh.get("label", "")))
        pts = sh.get("points") or []
        if not label or not pts:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        y_center = 0.5 * (y_min + y_max)
        height = max(1.0, y_max - y_min)
        items.append((y_center, x_min, height, label))

    if not items:
        return ""

    items.sort(key=lambda t: (t[0], t[1]))
    median_h = sorted(t[2] for t in items)[len(items) // 2]
    line_tol = max(12.0, 0.6 * median_h)

    lines: list[list[tuple[float, str]]] = []
    line_ys: list[float] = []
    for y_c, x_m, _, lbl in items:
        if not lines or abs(y_c - line_ys[-1]) > line_tol:
            lines.append([(x_m, lbl)])
            line_ys.append(y_c)
        else:
            lines[-1].append((x_m, lbl))
            # Running average keeps line center stable across slight skew.
            line_ys[-1] = 0.7 * line_ys[-1] + 0.3 * y_c

    rendered_lines = []
    for line in lines:
        line.sort(key=lambda p: p[0])
        rendered_lines.append(" ".join(lbl for _, lbl in line))
    return "\n".join(rendered_lines).strip()


def fast_scan_images(root: Path, max_files: int | None = None) -> list[Path]:
    """Use os.scandir iteratively for fast enumeration across 1M+ image directories."""
    found: list[Path] = []
    stack = [str(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in IMAGE_EXTS:
                            found.append(Path(entry.path))
                            if max_files is not None and len(found) >= max_files:
                                return found
        except OSError:
            continue
    return found


def index_images_by_stem(root: Path) -> dict[str, Path]:
    return {p.stem.lower(): p for p in fast_scan_images(root)}


def collect_banglawriting_and_bongabdo(input_root: Path) -> list[dict[str, str]]:
    """Collect full-page handwritten samples from BanglaWriting and Bongabdo."""
    records: list[dict[str, str]] = []
    txt_by_ds_root: dict[Path, list[Path]] = {}
    for txt_path in input_root.rglob("*.txt"):
        if "annotations" not in str(txt_path.parent).lower():
            continue
        # Dataset root sits one level above Annotations/ (works for both /kaggle/input/<ds> and /kaggle/input/datasets/<owner>/<ds>).
        ds_root = txt_path.parent.parent
        txt_by_ds_root.setdefault(ds_root, []).append(txt_path)

    for ds_root, txt_files in txt_by_ds_root.items():
        stem_map = index_images_by_stem(ds_root)
        matched = 0
        for txt_path in txt_files:
            img_path = stem_map.get(txt_path.stem.lower())
            if img_path is None:
                continue
            try:
                text = normalize_text(txt_path.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            if len(text) < 2:
                continue
            records.append(
                {
                    "image_path": str(img_path),
                    "text": text,
                    "prompt": PAGE_PROMPT,
                    "source": ds_root.name,
                }
            )
            matched += 1
        if matched:
            log(f"[Dataset] {ds_root.name}: collected {matched} handwritten annotation pages")
    return records


def collect_lekhaset(input_root: Path) -> list[dict[str, str]]:
    """Collect LabelMe paragraph annotations and/or word images from LekhaSet."""
    records: list[dict[str, str]] = []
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
            json_path.with_suffix(".jpg"),
            json_path.with_suffix(".png"),
        ]
        img_path = next((c for c in candidates if c.exists()), None)
        if img_path is None:
            continue

        text = sort_labelme_shapes_to_text(data.get("shapes", []))
        if len(text) < 2:
            continue
        records.append(
            {
                "image_path": str(img_path),
                "text": text,
                "prompt": PAGE_PROMPT,
                "source": "lekhaset",
            }
        )
    if records:
        log(f"[Dataset] LekhaSet: collected {len(records)} handwritten paragraphs")
    return records


def collect_ocr_1m_words(input_root: Path, limit: int, seed: int) -> list[dict[str, str]]:
    """Collect word-level samples from mnsm92/bengali-ocr-dataset-1m (`<id>_<word>.jpg`)."""
    ocr_dirs: list[Path] = []
    for root, dirs, _ in os.walk(input_root):
        for d in dirs:
            dl = d.lower()
            if dl == "data_10m" or "bengali-ocr-dataset-1m" in dl:
                ocr_dirs.append(Path(root) / d)

    candidates: list[Path] = []
    for ocr_dir in ocr_dirs:
        for p in fast_scan_images(ocr_dir):
            if "_" in p.stem:
                candidates.append(p)

    if not candidates:
        return []

    rng = random.Random(seed)
    rng.shuffle(candidates)

    records: list[dict[str, str]] = []
    for p in candidates:
        parts = p.stem.split("_", 1)
        if len(parts) != 2:
            continue
        label = normalize_text(parts[1])
        if not label or not re.search(r"[\u0980-\u09FF]", label):
            continue
        records.append(
            {
                "image_path": str(p),
                "text": label,
                "prompt": WORD_PROMPT,
                "source": "bengali_ocr_1m",
            }
        )
        if len(records) >= limit:
            break

    log(f"[Dataset] Bengali OCR 1M pool: sampled {len(records)} word images")
    return records


def collect_iiit_synthetic(input_root: Path, limit: int, seed: int) -> list[dict[str, str]]:
    """Optional fallback if IIIT-Synthetic-IndicSTR-Bengali is attached."""
    records: list[dict[str, str]] = []
    for gt_file in input_root.rglob("*_gt.txt"):
        base_dir = gt_file.parent
        try:
            lines = gt_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            if "\t" not in line:
                continue
            rel, lbl = line.split("\t", 1)
            lbl = normalize_text(lbl)
            img_path = base_dir / rel.strip()
            if lbl and img_path.exists():
                records.append(
                    {
                        "image_path": str(img_path),
                        "text": lbl,
                        "prompt": WORD_PROMPT,
                        "source": "iiit_bengali",
                    }
                )
    if not records:
        return []
    rng = random.Random(seed)
    rng.shuffle(records)
    records = records[:limit]
    log(f"[Dataset] IIIT Bengali: sampled {len(records)} word images")
    return records


def build_or_load_manifest(
    input_root: Path,
    manifest_dir: Path,
    total_samples: int,
    val_samples: int,
    handwritten_repeat: int,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train_manifest = manifest_dir / "train_manifest.jsonl"
    val_manifest = manifest_dir / "val_manifest.jsonl"

    if train_manifest.exists() and val_manifest.exists():
        log(f"[Manifest] Reusing existing split from {manifest_dir}")
        train_recs = [json.loads(line) for line in train_manifest.read_text(encoding="utf-8").splitlines() if line]
        val_recs = [json.loads(line) for line in val_manifest.read_text(encoding="utf-8").splitlines() if line]
        return train_recs, val_recs

    handwritten = []
    handwritten.extend(collect_banglawriting_and_bongabdo(input_root))
    handwritten.extend(collect_lekhaset(input_root))

    rng = random.Random(seed)
    rng.shuffle(handwritten)

    # Reserve up to 300 real handwritten pages + up to 700 word OCR samples for validation.
    hw_val_count = min(300, max(0, len(handwritten) // 10))
    hw_val = handwritten[:hw_val_count]
    hw_train = handwritten[hw_val_count:]

    hw_train_weighted = hw_train * max(1, handwritten_repeat)
    needed_ocr = max(0, (total_samples + val_samples) - len(hw_train_weighted) - len(hw_val))

    ocr_records = collect_ocr_1m_words(input_root, limit=needed_ocr, seed=seed)
    if len(ocr_records) < needed_ocr:
        extra = collect_iiit_synthetic(input_root, limit=needed_ocr - len(ocr_records), seed=seed)
        ocr_records.extend(extra)

    ocr_val_count = max(0, val_samples - len(hw_val))
    ocr_val = ocr_records[:ocr_val_count]
    ocr_train = ocr_records[ocr_val_count:]

    train_recs = (hw_train_weighted + ocr_train)[:total_samples]
    val_recs = (hw_val + ocr_val)[:val_samples]

    if not train_recs:
        raise RuntimeError(
            f"No training samples found under {input_root}. "
            "Attach mnsm92/bengali-ocr-dataset-1m and/or handwritten datasets in Kaggle Input."
        )

    rng.shuffle(train_recs)

    if is_main_process():
        manifest_dir.mkdir(parents=True, exist_ok=True)
        train_manifest.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs),
            encoding="utf-8",
        )
        val_manifest.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs),
            encoding="utf-8",
        )
    # Wait on DDP ranks if needed so all ranks see manifest files.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    log(
        f"[Manifest] Built split -> Train: {len(train_recs)} "
        f"(handwritten_weighted={len(hw_train_weighted)}, ocr={len(ocr_train)}) | "
        f"Val: {len(val_recs)}"
    )
    return train_recs, val_recs


class BanglaTranscriptionDataset(Dataset):
    def __init__(self, records: list[dict[str, str]], max_page_edge: int = 768, max_word_edge: int = 384):
        self.records = records
        self.max_page_edge = max_page_edge
        self.max_word_edge = max_word_edge

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, path: str, is_page: bool) -> Image.Image:
        max_edge = self.max_page_edge if is_page else self.max_word_edge
        with Image.open(path) as im:
            img = im.convert("RGB")
        w, h = img.size
        # Ensure small word images stay legible (>= 28px) while capping large pages.
        if min(w, h) < 28:
            scale_up = 28.0 / max(1, min(w, h))
            img = img.resize((max(28, int(w * scale_up)), max(28, int(h * scale_up))), Image.Resampling.BICUBIC)
            w, h = img.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            img = img.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.Resampling.LANCZOS)
        return img

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        is_page = rec.get("prompt") == PAGE_PROMPT
        try:
            img = self._load_image(rec["image_path"], is_page=is_page)
        except Exception:
            # Fallback blank image on corrupt file so a 100k run never crashes mid-epoch.
            img = Image.new("RGB", (64, 32), color=(255, 255, 255))
        return {
            "image": img,
            "prompt": rec["prompt"],
            "text": rec["text"],
        }


def apply_chat_template_safe(processor: Any, messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


@dataclass
class VisionOCRCollator:
    processor: Any
    max_seq_length: int = 1024

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [f["image"] for f in features]
        full_texts: list[str] = []
        prompt_texts: list[str] = []

        for f in features:
            user_msg = {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f["prompt"]},
                ],
            }
            asst_msg = {
                "role": "assistant",
                "content": [{"type": "text", "text": f["text"]}],
            }
            full_texts.append(
                apply_chat_template_safe(self.processor, [user_msg, asst_msg], add_generation_prompt=False)
            )
            prompt_texts.append(
                apply_chat_template_safe(self.processor, [user_msg], add_generation_prompt=True)
            )

        self.processor.tokenizer.padding_side = "right"
        batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        # Truncate all sequence-aligned tensors uniformly (including mm_token_type_ids)
        # so get_rope_index never sees mismatched sequence dimensions.
        orig_seq_len = batch["input_ids"].shape[1]
        if orig_seq_len > self.max_seq_length:
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == orig_seq_len:
                    batch[k] = v[:, : self.max_seq_length]

        labels = batch["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id

        for i, (p_txt, img) in enumerate(zip(prompt_texts, images)):
            p_out = self.processor(
                text=[p_txt],
                images=[img],
                padding=False,
                return_tensors="pt",
            )
            prompt_len = min(p_out["input_ids"].shape[1], labels.shape[1])
            labels[i, :prompt_len] = -100

        if pad_id is not None:
            labels[batch["input_ids"] == pad_id] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


class WallClockStopCallback(TrainerCallback):
    """Stop training cleanly before Kaggle's 12-hour hard kill so outputs persist."""

    def __init__(self, start_time: float, max_hours: float):
        self.start_time = start_time
        self.max_seconds = max_hours * 3600.0

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.monotonic() - self.start_time
        if elapsed >= self.max_seconds:
            log(f"[WallClock] Reached {elapsed / 3600:.2f}h limit. Saving checkpoint & stopping cleanly.")
            control.should_save = True
            control.should_training_stop = True
        return control


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen3.5-9B / Qwen3-VL on 1 lakh Bangla OCR samples.")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--output-dir", default="/kaggle/working/bangla_vlm_100k")
    parser.add_argument("--total-samples", type=int, default=100_000)
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--handwritten-repeat", type=int, default=3)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-page-edge", type=int, default=512)
    parser.add_argument("--max-word-edge", type=int, default=336)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=400)
    parser.add_argument("--max-hours", type=float, default=11.0)
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_latest_checkpoint(output_dir: Path) -> str | None:
    ckpts = sorted(
        glob.glob(str(output_dir / "checkpoint-*")),
        key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else -1,
    )
    return ckpts[-1] if ckpts else None


def main() -> None:
    start_time = time.monotonic()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    # T4 (sm_75) lacks hardware BF16 Tensor Cores; only enable BF16 on Ampere+ (sm_80+).
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    log(f"[Setup] model={args.model_id} | world_size={world_size} | dtype={compute_dtype}")

    train_recs, val_recs = build_or_load_manifest(
        input_root=Path(args.input_root),
        manifest_dir=output_dir / "manifests",
        total_samples=args.total_samples,
        val_samples=args.val_samples,
        handwritten_repeat=args.handwritten_repeat,
        seed=args.seed,
    )

    processor = AutoProcessor.from_pretrained(args.model_id)
    cfg = AutoConfig.from_pretrained(args.model_id)
    prequantized = getattr(cfg, "quantization_config", None) is not None

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_map: Any = {"": local_rank} if world_size > 1 else "auto"
    load_kwargs: dict[str, Any] = {
        "dtype": compute_dtype,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
    }
    if world_size == 1 and gpu_count > 1:
        # Shard 27B across multiple T4s while reserving ~2 GiB/GPU for activations and gradients.
        load_kwargs["max_memory"] = {i: "13500MiB" for i in range(gpu_count)}
    if not prequantized:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head", "embed_tokens", "mtp"],
        )

    model = AutoModelForImageTextToText.from_pretrained(args.model_id, **load_kwargs)
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
    if is_main_process():
        model.print_trainable_parameters()

    train_ds = BanglaTranscriptionDataset(
        train_recs, max_page_edge=args.max_page_edge, max_word_edge=args.max_word_edge
    )
    val_ds = BanglaTranscriptionDataset(
        val_recs, max_page_edge=args.max_page_edge, max_word_edge=args.max_word_edge
    )
    collator = VisionOCRCollator(processor=processor, max_seq_length=args.max_seq_length)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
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
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[WallClockStopCallback(start_time=start_time, max_hours=args.max_hours)],
    )

    resume_ckpt = args.resume_from.strip() or find_latest_checkpoint(output_dir)
    if resume_ckpt:
        log(f"[Resume] Continuing from {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    if is_main_process():
        final_dir = output_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(final_dir))
        processor.save_pretrained(str(final_dir))
        log(f"[Done] Saved LoRA adapter + processor to {final_dir}")


if __name__ == "__main__":
    main()
