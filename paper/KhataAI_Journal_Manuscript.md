# KhataAI: Two-Stage Vision-Language Fine-Tuning for Handwritten Bangla Script Transcription and Rubric-Aligned HSC Physics Exam Evaluation

**Authors:** Md Asikur Rahman¹˒\* `[Co-authors To Be Added]`  
**Affiliation:** ¹Department of `[Department Name]`, Rajshahi University of Engineering & Technology (RUET), Rajshahi, Bangladesh  
**Code & Reproducible Pipelines:** https://github.com/asikr048/KhataAI-Bangla-100K-OCR  

---

## Abstract

Automated evaluation of handwritten STEM examination scripts in low-resource languages such as Bangla remains an open multimodal challenge, requiring simultaneous mastery of unconstrained cursive Bengali orthography (conjuncts and vowel diacritics), English technical terms, LaTeX mathematical derivations, and strict rubric-aligned partial-credit reasoning. We introduce **KhataAI**, an end-to-end multimodal framework built on the early-fusion vision-language model `Qwen/Qwen3.5-9B`, accompanied by two curated resources: (1) **`KhataAI-Physics-Eval`**, an anonymized, student-split benchmark of **65 real HSC Physics students** (**318 exam pages**, **505 human teacher-graded subquestions**) across three institutional examinations (`EXAM_001`–`EXAM_003`) with detailed marking rubrics; and (2) a reproducible **multi-granularity Bangla handwritten training pipeline** aggregating verified public corpora (`PATRA`, `BanglaWriting`, `Bongabdo`, `LekhaSet`, `BN-HTRd`, and `Bengali OCR Dataset 1M`). To make 9B vision-language QLoRA viable on commodity dual-T4 (`2 × 15.64 GB`) GPUs, we introduce three engineering optimizations: hardware-guarded `float16` quantization avoiding FP32 vocabulary/vision bloat (`vocab_size = 248,320`), exact thinking-template alignment (`enable_thinking=False`) for loss masking, and uniform sequence truncation across multimodal position-type tensors. Evaluated zero-shot on 60 held-out exam pages (`123` subquestions), `Qwen/Qwen3.5-9B` achieves `47.97%` valid JSON parsing and `37.29%` exact mark agreement. Phase 1A OCR fine-tuning (1,916 steps across ~61.3K samples) lifts JSON validity and subquestion parsing to **`100.00%`** and exact mark match to **`47.97%`** (`63.54%` mark score accuracy, `92.20%` aggregate total score accuracy), while achieving `9.05%` CER on single-word OCR. Error analysis reveals that word-dominated training (`98.2%` words at `512 px` with frozen vision layers) induces full-page hallucinations; accordingly, we formulate **Phase 1B** (pure handwritten page/line Vision+LLM QLoRA at `768 px`) and **Phase 2** (rubric-aligned grading SFT), with final comparative results reserved for `[TABLE II / TABLE III — PENDING PHASE 1B & PHASE 2 COMPLETION]`.

**Keywords:** Bangla Handwritten Text Recognition, Vision-Language Models, Automated Essay & STEM Grading, QLoRA, Qwen3.5, Multimodal Document Understanding.

---

## 1. Introduction

Grading handwritten Science, Technology, Engineering, and Mathematics (STEM) examination scripts in South Asian secondary and higher-secondary education (such as Bangladesh's Higher Secondary Certificate [HSC] Physics examinations) is overwhelmingly manual, time-consuming, and prone to inter-grader fatigue. Unlike multiple-choice tests or printed English essays, HSC Physics answer sheets (*khatas*) combine:

1. **Unconstrained Bangla handwriting** with dense consonant conjuncts (*juktakkhor*) and sub/superscript vowel modifiers (*kar*/*phala*),
2. **Code-switched English terminology** (e.g., unit symbols, institution headers, technical terms),
3. **Multi-step mathematical derivations** containing fractions, exponents, Greek symbols ($\eta$, $\theta$, $\mu$), and SI units, and
4. **Strict step-wise marking rubrics** where partial credit or zero credit depends on fine-grained conceptual precision (e.g., penalizing a colloquial definition of capacitance when the formal unit-potential-rise condition $V = 1\text{ V}$ is omitted).

Conventional Optical Character Recognition (OCR) pipelines cascade a text detector/recognizer with a text-only Large Language Model (LLM). While specialized OCR models perform strongly on clean printed documents, they discard spatial layout and struggle on messy handwritten math, causing cascading errors in downstream grading. Conversely, recent early-fusion Vision-Language Models (VLMs) such as `Qwen/Qwen3.5-9B` process raw image patches and text tokens jointly, enabling end-to-end transcription and rubric scoring in a single model.

However, deploying and fine-tuning modern 9B-class VLMs on Bangla exam scripts faces three practical barriers: (i) severe scarcity of real, rubric-graded handwritten Bangla STEM benchmarks; (ii) acute sensitivity to training-data granularity (word-level OCR corpora fail to generalize to dense multi-line handwritten pages); and (iii) tight VRAM constraints on accessible academic GPUs (`15–16 GB` T4 GPUs), where standard QLoRA wrappers (`prepare_model_for_kbit_training`) cast large multilingual embedding/output heads and vision encoders to FP32, causing immediate out-of-memory (OOM) failures.

### Research Questions
This manuscript addresses four research questions:
* **RQ1 (Format & Granularity):** How does training granularity (word-dominant OCR vs. pure multi-line/page handwritten training) affect full-page Bangla transcription fidelity and hallucination rates?
* **RQ2 (End-to-End Grading Accuracy):** To what extent does two-stage VLM fine-tuning (Phase 1 Bangla handwriting adaptation + Phase 2 rubric-aligned SFT) improve mark prediction against human teachers compared to zero-shot VLMs and modular OCR+LLM baselines?
* **RQ3 (Architectural & Hardware Efficiency):** Can a 9B hybrid Attention/DeltaNet VLM (`Qwen/Qwen3.5-9B`) be fine-tuned with both Vision and Language LoRA on dual 15.6 GB T4 GPUs without quantization degradation?
* **RQ4 (Agreement with Frontier Cloud Models):** How closely does an open-weight 9B fine-tuned model match human examiners relative to proprietary cloud baselines (`Gemini Flash`)? `[TO BE COMPLETED IN PHASE 2]`

### Summary of Contributions
1. **`KhataAI-Physics-Eval` Benchmark:** A student-split, PII-anonymized multimodal exam evaluation dataset comprising **65 students**, **318 high-resolution pages**, and **505 human teacher-graded subquestions** across three HSC Physics exams (`EXAM_001`–`EXAM_003`), complete with question papers, marking rubrics, and diagram crops.
2. **Reproducible Multi-Granularity Training Pipeline:** Open-source dataset builders (`build_bangla_100k_journal_db.py` and `build_bangla_1000_db.py`) unifying five verified public Bangla handwriting and OCR corpora across page, line, handwritten-word, and printed-word granularities.
3. **Memory-Safe T4 QLoRA Recipe for Hybrid VLMs:** Practical engineering fixes for `Qwen3.5-9B` (`vocab_size = 248,320`) including hardware-guarded `float16`, selective `llm_int8_skip_modules`, `enable_thinking=False` loss masking, and uniform multimodal tensor truncation.
4. **Empirical Diagnosis of Word-to-Page Transfer Failure:** Quantitative and qualitative evidence showing how 98%-word pre-training achieves `100%` JSON validity yet hallucinates on full pages, motivating our ongoing Phase 1B high-resolution Vision+LLM training.

---

## 2. Related Work

### 2.1 Bangla Handwritten Text Recognition Corpora
Early Bengali handwriting benchmarks focused on isolated characters and digits, including **Ekush** and **NumtaDB**. Subsequent datasets introduced word-level and page-level annotations: **BanglaWriting** [Mridha et al., 2021] provides 260 single-page scripts from 260 writers with word-level bounding boxes; **PATRA** (`csai-hcr`) contributes 996 high-resolution scanned pages derived from 27 script-complete Bengali paragraphs covering complex conjuncts; **BN-HTRd** (CC-BY 4.0) supplies document-level scripts and line images derived from BBC Bangla news articles; and **Bongabdo** and **LekhaSet** provide full-page and paragraph-level handwritten scripts with LabelMe word polygons. While these corpora advance general Bangla HTR, none contain STEM mathematical derivations, physics diagrams, or teacher-assigned exam marks.

### 2.2 Multimodal Vision-Language Models and Automated Grading
Modern VLMs—such as the **Qwen3-VL** and early-fusion **Qwen3.5** series—preserve native image aspect ratios via dynamic spatial patching and natively support structured JSON output. Concurrently, recent domain benchmarks such as **KhatianDoc** (2026) demonstrate that zero-shot frontier VLMs still exhibit substantial character and reasoning errors on specialized handwritten Bengali documents. Fine-tuning VLMs via 4-bit NormalFloat QLoRA enables domain adaptation on single-node GPUs, though existing automated exam-grading literature focuses largely on typed English responses rather than photographed handwritten South Asian STEM scripts.

---

## 3. Datasets and Benchmark Construction

### 3.1 `KhataAI-Physics-Eval`: Original Exam Benchmark (`aiTrainingData`)
We collected real student answer scripts from three HSC Physics examinations conducted across two Bangladeshi institutions (`MOTTALEB Physics & Math Care` and `HIMEL PHYSICS CARE`). Table 1 summarizes the verified composition after deduplication and student-level splitting.

**Table 1: Statistics of `KhataAI-Physics-Eval` (`khataai_exam_journal_db`)**

| Split / Subset | Students (`script_id`) | Exam Pages | Subquestion Marks | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `EXAM_001` (Physics 2nd Paper) | 2 | 24 | `[Per-exam count]` | 75-mark full paper (Written 50 + MCQ 25) |
| `EXAM_002` (Fluids, Density & Pressure) | 11 | 58 | `[Per-exam count]` | 30-mark topical test |
| `EXAM_003` (Electrostatics) | 52 | 236 | `[Per-exam count]` | 30-mark topical test; includes red-ink teacher notes |
| **Train Split (Student-Disjoint)** | **43** | **201** | — | Zero student overlap with val/test |
| **Validation Split (Student-Disjoint)** | **11** | **59** | — | Used for checkpoint selection |
| **Test Split (Student-Disjoint)** | **11** | **58** | — | Frozen held-out evaluation split |
| **Total** | **65** | **318** | **505** | `3` pages with annotated diagram crops |

**Privacy & De-Identification Protocol:** All personally identifiable student metadata (`student_name`, `college`) were stripped and replaced by cryptographic identifiers (`student_hash`, `script_id`). Printed student-name/batch header strips occupying the top `13%` of Page 1 in `EXAM_002` and `EXAM_003` were blurred via Gaussian filtering (`radius=18`).

**Transcription Coverage & Verification Status:** Merging verbatim annotations from `diagram_crops_dataset.json` (`35` pages across 5 scripts, with header PII redacted) and `EXAM_003/transcriptions.txt` (`401` per-student subquestion `[Transcribed Text]` blocks mapped onto `217` pages) yields **`252 / 318` (79.2%)** pages with real student-specific text. The remaining **`66` pages** (from `EXAM_001` and `EXAM_002`, where legacy exports contained only repeated banners or templated topic summaries) are explicitly marked `has_real_transcript: false` and queued in `verbatim_review_queue.csv` for manual human verification prior to public OCR benchmark release.

---

### 3.2 External Multi-Granularity Training Corpus (Held Strictly Disjoint from `KhataAI-Physics-Eval`)
To prevent any test-set contamination, `aiTrainingData` is completely excluded from all Phase 1 OCR training runs. We construct two external training configurations:

1. **Phase 1A Corpus (`100,000` samples; `val = 500`):** Combines `260` `BanglaWriting` pages, `111` `Bongabdo` pages, and `305` `LekhaSet` paragraphs (repeated $3\times$ to `1,827` page samples) with `98,173` single-word crops sampled from `Bengali OCR Dataset 1M` (`98.2%` words, `1.8%` pages).
2. **Phase 1B Corpus (Pure Handwritten Pages & Lines):** Drops all `98k` printed word crops and trains exclusively on real handwritten full pages (`BanglaWriting`, `Bongabdo`, `PATRA`, `BN-HTRd`, `LekhaSet`) up-weighted $2\times$, combined with real handwritten multi-word line crops extracted from `BN-HTRd` (up to `2,500` lines parsed from `.xlsx` word-level XML tables) and `LekhaSet` (up to `3,000` lines clustered from LabelMe polygons). `120` pages and `80` lines are held out for internal Phase 1B validation.

*(In addition, our open repository provides `build_bangla_100k_journal_db.py` to export a unified 105,000-image four-granularity corpus [`page`, `handwritten_line`, `handwritten_word`, `ocr_word`] and `build_bangla_1000_db.py` for a curated 1,000-page handwritten split [`629` PATRA + `260` BanglaWriting + `111` Bongabdo].)*

---

## 4. Methodology

### 4.1 Backbone Architecture
We adopt **`Qwen/Qwen3.5-9B`** (Apache 2.0), a native early-fusion multimodal model combining a 27-block Vision Transformer (`visual`, featuring a `Conv3d` patch embedding and linear `qkv`, `proj`, `linear_fc1`, `linear_fc2` projections) with a hybrid Attention + Gated DeltaNet language backbone (`vocab_size = 248,320`, `hidden_size = 4096`).

### 4.2 Two-Stage Fine-Tuning Pipeline
* **Stage 1A (Large-Scale Bangla OCR SFT):** Language-model QLoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `r=16`, `alpha=32`) trained on the 100K word-heavy corpus at `max_page_edge = 512`, `max_seq_length = 1024`.
* **Stage 1B (High-Resolution Handwritten Vision+LLM QLoRA — *Currently Running*):** Initialized cleanly from base `Qwen/Qwen3.5-9B` (avoiding word-guessing bias from Phase 1A) with LoRA attached jointly to **top ViT blocks (`blocks 23–26`) + multimodal `merger` + all language attention and Gated DeltaNet linear layers**, excluding `Conv3d` (`patch_embed.proj`), `lm_head`, `embed_tokens`, and `mtp`. Trained for `2.0` epochs (`1,238` optimizer steps, `lr = 1e-4`, `max_page_edge = 768`, `max_line_edge = 512`, `max_seq_length = 1024`).
* **Stage 2 (Rubric-Aligned Exam Grading SFT — *Planned*):** Supervised fine-tuning on the student-disjoint `KhataAI-Physics-Eval` training fold (`43` students / `201` pages) using question papers, rubrics, and `evaluations_on_page` with structured JSON outputs and optional Phase 1B experience replay.

### 4.3 Memory-Safe `2 × T4` QLoRA Optimization
1. **Preventing FP32 Vocabulary & Vision Bloat:** Standard `prepare_model_for_kbit_training()` upcasts non-quantized parameters to `float32`, which adds $>4\text{ GB}$ on a `248,320`-token vocabulary + ViT encoder. Instead, we freeze all base weights, specify `llm_int8_skip_modules=["visual", "lm_head", "embed_tokens", "mtp"]` in `float16`, enable input gradients (`enable_input_require_grads()`) and non-reentrant gradient checkpointing, and cast **only** trainable LoRA parameters to `float32` for `GradScaler` stability.
2. **Hardware-Guarded Precision:** Because PyTorch reports software-emulated BF16 support on Turing (`sm_75`) T4 GPUs, we explicitly enforce `compute_dtype = torch.float16` when `get_device_capability()[0] < 8`.
3. **Thinking-Template Alignment:** Inspecting `Qwen/Qwen3.5-9B`'s `chat_template.jinja` shows that assistant turns prepend `<think>\n\n</think>\n\n` when `enable_thinking=False`. Passing `enable_thinking=False` during both training and inference ensures exact prompt-token masking (`-100` up to the final `\n\n`) and eliminates spurious reasoning tokens during OCR.
4. **Uniform Multimodal Tensor Truncation:** Slicing only `input_ids` and `attention_mask` at `max_seq_length` causes shape mismatches with `mm_token_type_ids` inside `get_rope_index()`. Our collator uniformly truncates all 2D sequence-aligned tensors (`input_ids`, `attention_mask`, `mm_token_type_ids`).

---

## 5. Experimental Setup and Evaluation Metrics

* **Compute Environment:** Kaggle cloud `2 × NVIDIA Tesla T4` (`15.64 GB` VRAM each), PyTorch DistributedDataParallel (`torchrun --standalone --nproc_per_node=2`), `batch_size = 1` per GPU, `paged_adamw_8bit` optimizer, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
* **OCR Metrics:** Character Error Rate (`CER`) and Word Error Rate (`WER`) computed via `jiwer` after Unicode `NFKC` normalization and zero-width character (`\u200b`, `\u200c`, `\u200d`) removal.
* **Grading Metrics:** Valid JSON Rate (`%`), Subquestion Parse Rate (`%`), Exact Mark Match (`%`), Within-±0.5-Mark Agreement (`%`), Mean Absolute Error (`MAE` in marks), Mark Score Accuracy ($100 \times (1 - \text{MAE}/\overline{\text{max\_mark}})$), and Aggregate Total Score Accuracy ($100 \times (1 - |\sum \hat{y} - \sum y| / \sum \text{max\_mark})$).

---

## 6. Results and Analysis

### 6.1 Phase 1A Bangla OCR Results (Internal Validation)
Phase 1A (`Qwen/Qwen3.5-9B`) completed `1,916 / 3,125` steps (`0.613` epochs, ~61.3K samples) before hitting the `11.0`-hour session cap, reducing training loss from `1.178` (step 25) to `0.287` (step 1900). On `100` validation samples from Phase 1A:
* **Single-word OCR (`bengali_ocr_1m`, $n=33$):** **`9.05%` CER** / `36.36%` WER.
* **Full handwritten pages:** `65.55%` CER (`banglawriting`, $n=27$), `82.71%` CER (`Bongabdo1429`, $n=9$), and `193.33%` CER (`lekhaset`, $n=31$, inflated by greedy decoding repetition loops without `repetition_penalty`).

### 6.2 Held-Out Exam Evaluation on `KhataAI-Physics-Eval` (`60` Pages, `123` Subquestions)
Table 2 reports observed zero-shot and Phase 1A grading results alongside placeholders for the ongoing Phase 1B and planned Phase 2 / baseline runs. *(Using an explicit per-page JSON key skeleton fixed subquestion ID parsing from `33.33%` to `100.00%`.)*

**Table 2: Exam Grading Performance on `KhataAI-Physics-Eval` (`60` Stratified Pages, `123` Subquestions)**

| Model / Stage | JSON Valid (%) | Subq. Parsed (%) | Exact Match (%) | Within ±0.5 (%) | Score Acc. (%) | Total Acc. (%) | MAE (marks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot `Qwen/Qwen3.5-9B`** | 47.97 | 47.97 | 37.29 | 37.29 | 58.74 | 93.71 | 1.000 |
| **Phase 1A `Qwen/Qwen3.5-9B` (Words-heavy)** | **100.00** | **100.00** | 47.97 | 49.59 | 63.54 | 92.20 | 0.931 |
| **Phase 1B `Qwen/Qwen3.5-9B` (Handwriting V+L)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Phase 2 `Qwen/Qwen3.5-9B` (Rubric SFT)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Scaling / Cross-Family (`Qwen3.8-27B` / `Gemma 4`)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Cloud Reference (`Gemini 3.8 Flash`)** | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### 6.3 Held-Out Bangla Transcription on `KhataAI-Physics-Eval` (`252` Real-Transcript Pages)
**Table 3: Verbatim Bangla + Math Transcription on Held-Out `KhataAI` Pages (`[PENDING PHASE 1B COMPLETION]`)**

| Model / Stage | Page CER (%) ↓ | Page WER (%) ↓ | Word Recall (%) ↑ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Zero-Shot `Qwen/Qwen3.5-9B`** | `[TBD]` | `[TBD]` | `[TBD]` | Baseline on `diagram_crops` + `EXAM_003` real pages |
| **Phase 1A `Qwen/Qwen3.5-9B`** | `[TBD]` | `[TBD]` | `[TBD]` | Reads printed headers/math; hallucinates Bangla prose |
| **Phase 1B `Qwen/Qwen3.5-9B`** | `[TBD]` | `[TBD]` | `[TBD]` | Vision+LLM LoRA at `768 px` (currently running) |
| **Modular OCR Baseline (`PaddleOCR-VL` / `GLM-OCR`)** | `[TBD]` | `[TBD]` | `[TBD]` | Baseline C comparison |

### 6.4 Diagnostic Qualitative Findings (Phase 1A)
Inspecting `ocr_comparison.csv` on `EXAM_001`–`EXAM_003` confirms that Phase 1A substantially improved structured printed headers (`HIMEL PHYSICS CARE`, `Batch Time`) and algebraic expressions (`Q2 = 387/827 x 500 = 233.97 J`, `η = 53.20%`) over zero-shot, and drove valid JSON formatting from `47.97%` to `100.00%`. However, on dense handwritten Bangla prose, freezing the vision tower while training 98.2% on `512 px` single-word crops caused the language model to hallucinate fluent but incorrect Bangla sentences—directly justifying Phase 1B's joint Vision+LLM adaptation on pure handwritten pages and lines.

---

## 7. Limitations and Ethical Considerations

1. **Pending Verbatim Verification on 66 Pages:** While `252 / 318` pages carry student-specific transcriptions, `66` pages in `EXAM_001` and `EXAM_002` still require human verbatim transcription in `verbatim_review_queue.csv` before claiming full-corpus OCR ground truth.
2. **Limited Diagram Sample Size:** Only `3` pages in `master_multimodal_benchmark.json` contain annotated diagram crops; therefore, diagram grounding is treated as a qualitative case study unless additional diagram bounding boxes are annotated.
3. **Privacy & Consent:** All student names and college names were removed from metadata and masked on Page 1 images (`anonymized_headers: true`); manual visual verification of all anonymized images and institutional ethics approval `[IRB / Approval ID: TBD]` are required prior to public dataset redistribution.

---

## 8. Conclusion

We presented **KhataAI**, combining a new anonymized HSC Physics exam benchmark (`65` students, `318` pages, `505` human marks) with a resource-efficient `Qwen/Qwen3.5-9B` QLoRA training pipeline tailored for dual 15.6 GB T4 GPUs. Phase 1A already raises JSON subquestion parsing from `47.97%` to `100.00%` and exact mark match from `37.29%` to `47.97%` without any exam-domain fine-tuning, while diagnostic error analysis pinpointed why pure handwritten Vision+LLM training (Phase 1B) and rubric SFT (Phase 2) are essential. Final Phase 1B, Phase 2, and cross-family baseline results will be populated upon completion of the active Kaggle training runs.

---

## References

1. Mridha, M. F., Ohi, A. Q., Ali, M. A., Emon, M. I., & Kabir, M. M. (2021). *BanglaWriting: A multi-purpose offline Bangla handwriting dataset*. Data in Brief, 34, 106633.
2. Alam, T., et al. (2024). *BN-HTRd: A Benchmark Dataset for Document Level Offline Bangla Handwritten Text Recognition*. Mendeley Data (CC-BY 4.0).
3. CSAI Research Group. *PATRA (Page-level Annotated Text Recognition Assemblage) for Bengali Offline Handwriting Recognition* (`euler1729/csai-hcr`).
4. Bijoy, J. H., et al. *LekhaSet: Bangla Handwritten Paragraph and Word-Level Recognition Benchmark* (`junaeidhasanbijoy/lekhaset`).
5. *Bongabdo1429: Full-Page Offline Bangla Handwritten Text Recognition Dataset* (`joebeachcapital/handwritten-text-recognition-bongabdo`).
6. Alibaba Qwen Team (2026). *Qwen3.5 Technical Report & Model Card (`Qwen/Qwen3.5-9B`)*. Hugging Face.
7. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
8. *KhatianDoc: Diagnosing Multimodal LLM Failure on Bengali Legal Land Records* (2026). arXiv:2609.03597.
