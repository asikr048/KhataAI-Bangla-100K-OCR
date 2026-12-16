# KhataAI-Bangla-100K: Multi-Granularity Bangla Handwritten Transcription & Exam Evaluation

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Backbone: Qwen3.5-9B](https://img.shields.io/badge/Model-Qwen3.5--9B%20QLoRA-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-9B)
[![Platform: Kaggle T4 x2](https://img.shields.io/badge/Training-Kaggle%20T4%20x2-20BEFF.svg)](https://www.kaggle.com/)

Reproducible dataset builders, QLoRA training scripts, and multimodal benchmark evaluation pipelines for **KhataAI** — automated Bangla handwritten transcription and HSC Physics rubric-aligned exam evaluation.

---

## 1. Multi-Granularity 100,000+ Image Journal Dataset (`build_bangla_100k_journal_db.py`)

Large-scale Bangla OCR pipelines fail on full handwritten pages if trained mostly on single printed word crops. This repository builds a balanced **105,000-image multi-granularity database** combining verified human-transcribed datasets across **four granularities**:

| Tier / Granularity | Source Dataset(s) | Description | Target Share |
| :--- | :--- | :--- | :---: |
| **1. Full Handwritten Pages** | **PATRA** (`euler1729/csai-hcr`), **BNHTRd** (`kaidul007/bnhtrd`, CC-BY 4.0), **BanglaWriting** (`ayanwap7/banglawriting-with-page-level-annotations`), **Bongabdo** (`joebeachcapital/handwritten-text-recognition-bongabdo`), **LekhaSet** (`junaeidhasanbijoy/lekhaset`) | Full scanned handwritten paragraphs and pages (`max_edge=1024px`) with NFKC-normalized verbatim Unicode Bangla transcripts | ~1,800+ pages |
| **2. Handwritten Line Crops** | **BNHTRd** (`Lines/*.jpg` via `.xlsx` word sheets), **LekhaSet** (`Paragraph Annotations/*.json`) | Real multi-word handwritten text lines with exact ground-truth transcriptions | ~6,000+ lines |
| **3. Handwritten Word Crops** | **BanglaWriting_words** (`mdjakirhossen/banglawriting-word`), **LekhaSet** word polygons | Real human-written word crops (`max_edge=384px`) with verified `.txt` / JSON labels | ~45,000 words |
| **4. Printed / Rendered Word OCR** | **Bengali OCR Dataset 1M** (`mnsm92/bengali-ocr-dataset-1m`) | Diverse multi-font Bangla word images to scale vocabulary & conjunct coverage past 100K+ total samples | ~52,000+ words |

* **Cloud Builder (0 GPU hours):** [`kaggle_build_100k_db/kaggle_build_100k_db.ipynb`](kaggle_build_100k_db/kaggle_build_100k_db.ipynb) builds the complete `105,000`-image `train.jsonl` / `val.jsonl` / `test.jsonl` / `metadata.csv` dataset directly on Kaggle CPU.
* **Local 1,000-Page Handwritten Database Builder:** [`build_bangla_1000_db.py`](build_bangla_1000_db.py) constructs a curated `1,000`-page full-page handwritten split (`900 train / 100 val`, `185.16 MB`: `629` PATRA + `260` BanglaWriting + `111` Bongabdo).
* **KhataAI Original Exam Dataset Packager (`build_khataai_exam_journal_db.py`):** Packages the original HSC Physics student exam corpus (`65` students, `318` pages across `EXAM_001`–`EXAM_003`, `505` human-graded subquestions) into a student-split (`43` train / `11` val / `11` test), PII-anonymized release (`--anonymize-headers` blurs Page 1 printed name headers), merging real per-student transcripts (`252 / 318` pages covered from `diagram_crops_dataset.json` + `EXAM_003/transcriptions.txt`) and flagging the remaining `66` pages in `verbatim_review_queue.csv`.
* **Public Preview:** [`samples/`](samples/) contains `15` verified handwritten page images and UTF-8 transcripts (`5` each from PATRA, BanglaWriting, and Bongabdo) with [`samples/samples_index.csv`](samples/samples_index.csv).

---

## 2. Training Pipeline (`Qwen/Qwen3.5-9B` 4-Bit NF4 QLoRA on Kaggle `T4 x2`)

* [`train_bangla_100k.py`](train_bangla_100k.py) & [`kaggle_bangla_100k_training.ipynb`](kaggle_bangla_100k_training.ipynb)
* **Key engineering optimizations for Turing `T4 x2` (15.64 GB VRAM each):**
  * 2-GPU DDP via `torchrun --standalone --nproc_per_node=2`
  * Hardware `float16` compute (`get_device_capability(...)[0] >= 8` guard) + `llm_int8_skip_modules=["visual", "lm_head", "embed_tokens", "mtp"]` without FP32 weight upcasting
  * Exact `enable_thinking=False` alignment against `Qwen/Qwen3.5-9B`'s `chat_template.jinja` (`<think>\n\n</think>\n\n`) so loss is computed strictly on Bangla transcription tokens
  * Uniform sequence truncation across `input_ids`, `attention_mask`, and `mm_token_type_ids`
  * Periodic checkpoints + graceful wall-clock stop (`--max-hours 11.0`) for Kaggle's 12-hour session cap

---

## 3. Observed Benchmark Results (`eval_results/summary_metrics.json`)

Evaluated **Zero-Shot `Qwen/Qwen3.5-9B`** vs. **Phase 1A Fine-Tuned `Qwen/Qwen3.5-9B` (1,916 steps / ~61.3K samples)** on `60` stratified HSC Physics exam pages (`123` subquestions across `EXAM_001`, `EXAM_002`, `EXAM_003` against human teacher ground-truth marks):

| Metric | Zero-Shot `Qwen/Qwen3.5-9B` | Trained `Qwen/Qwen3.5-9B` (Phase 1A) |
| :--- | :---: | :---: |
| **Valid JSON Rate** | 21.95% | **100.00%** |
| **Subquestions Parsed** | 13.82% (17/123) | **33.33%** (41/123) |
| **Exact Mark Match (on parsed)** | 29.41% | **70.73%** (29/41) |
| **Within ±0.5 Mark (on parsed)** | 29.41% | **70.73%** (29/41) |
| **Mark Score Accuracy (`1 - MAE/max`, on parsed)** | 63.41% (`MAE 0.882`) | **84.95%** (`MAE 0.341`) |

> **Findings for Phase 1B & Phase 2:** Training predominantly on single printed words (`98.2%` of Phase 1A) boosted JSON compliance (`100%`) and single-word Bangla OCR (`9.05%` CER on `bengali_ocr_1m`), while dense handwritten exam pages still suffered from low input resolution (`512px`) and frozen vision layers. Using the multi-granularity `105K` builder (`max_page_edge=1024`) with vision+language LoRA and Phase 2 rubric SFT directly addresses this gap.

---

## 4. Quickstart

### Build the Anonymized KhataAI Exam Benchmark Locally
```bash
python build_khataai_exam_journal_db.py --src-root "path/to/aiTrainingData" --anonymize-headers
```

### Build the 1,000-Page Handwritten Database Locally
```bash
python build_bangla_1000_db.py --target-count 1000 --val-count 100 --max-edge 1280
```

### Build the 105,000-Image Multi-Granularity Database (on Kaggle or Local)
```bash
python build_bangla_100k_journal_db.py --input-root /kaggle/input --out-dir ./khataai_bangla_100k_db --target-total 105000
```

### Train on Kaggle `T4 x2` (DDP)
```bash
torchrun --standalone --nproc_per_node=2 train_bangla_100k.py \
  --model-id Qwen/Qwen3.5-9B \
  --total-samples 100000 \
  --batch-size 1 \
  --grad-accum 16 \
  --max-hours 11.0
```

---

## 5. Repository Structure

```text
├── build_khataai_exam_journal_db.py     # Anonymized student-split KhataAI exam DB packager
├── build_bangla_100k_journal_db.py      # 105K+ multi-granularity journal DB builder (incl. BNHTRd)
├── build_bangla_1000_db.py              # 1,000-page curated handwritten DB builder
├── train_bangla_100k.py                 # Resumable 2x T4 DDP QLoRA trainer
├── kaggle_bangla_100k_training.ipynb    # Self-contained Kaggle training notebook
├── kernel-metadata.json                 # Kaggle kernel metadata (training)
├── kaggle_build_100k_db/                # Kaggle CPU 105K dataset builder kernel
├── eval_kernel/                         # Master benchmark evaluation kernel
├── eval_results/summary_metrics.json    # Observed Zero-Shot vs Phase 1A metrics
├── samples/                             # 15 public sample pages & transcripts
├── CITATION.cff
└── LICENSE
```

---

## 6. Dataset Citations

If you build upon the underlying corpora aggregated by this pipeline, please cite the original dataset authors:
* **PATRA (`csai-hcr`)**: Page-level Annotated Text Recognition Assemblage for Bengali offline HTR (996 high-resolution pages).
* **BanglaWriting**: Mridha et al., *"BanglaWriting: A multi-purpose offline Bangla handwriting dataset"*, Data in Brief, Vol. 34, 2021.
* **Bongabdo**: Full-page Bengali Handwritten Text Recognition dataset (`Bongabdo1429`).
* **LekhaSet**: Bangla handwritten paragraph & word-level LabelMe annotated dataset.
* **Bengali OCR Dataset 1M**: Large-scale Bengali word OCR corpus (`mnsm92/bengali-ocr-dataset-1m`).
