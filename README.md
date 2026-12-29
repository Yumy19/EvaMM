# EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning

[![arXiv](https://img.shields.io/badge/arXiv-2612.18196-b31b1b.svg)](https://arxiv.org/abs/2612.18196)
[![Python 3.11–3.14](https://img.shields.io/badge/Python-3.11--3.14-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

[Main Results](#main-results) · [Setup](#setup) · [Data Preparation](#data-preparation) · [Memory Construction](#memory-construction) · [Evaluation](#evaluation) · [Citation](#citation)

**EvaMM** is a multimodal memory framework for relational evidence access in long videos. During memory construction, it groups mutually supporting observations into *Evidence Notes* and dynamically organizes related Notes into *Events* spanning coherent activities. During retrieval, a match on either a Note or an Event summary returns the corresponding Event with all its Notes, while indexed video frames support on-demand visual retrieval. To retrieve evidence across Events, EvaMM can use relations expressed or implied by the question to link queries within a search or anchor a search to previously retrieved instances. Across retrieval rounds, an *Evidence Ledger* organizes the retrieved evidence and preserves the relational paths from linked searches.

<p align="center">
  <img src="assets/overview.png" alt="EvaMM Overview" width="100%">
</p>

## Main Results

Multiple-choice accuracy (%) on three long-video QA benchmarks under the unified Qwen3.8-27B reasoning backbone.

| Method                                                      | EgoLifeQA | Ego-R1 Bench | Video-MME (Long) |
|:------------------------------------------------------------|:---------:|:------------:|:----------------:|
| Direct                                                      | 40.0      | 42.3         | 69.7             |
| [WorldMM](https://github.com/wgcyeo/WorldMM)                 | 64.4      | 68.7         | —                |
| [MAGIC-Video](https://github.com/lijiazheng0917/MAGIC-video) | 68.6      | 71.7         | —                |
| [EgoCITE](https://github.com/lezhangleonard/EgoCITE)         | 69.4      | 73.3         | —                |
| [MERIT](https://github.com/choi-yeeun/MERIT)                 | 70.6      | 73.0         | 74.0             |
| **EvaMM**                                                   | **78.6**  | **78.0**     | **80.0**         |

*Direct evaluates Qwen3.8-27B without a memory system; — denotes baselines not evaluated on Video-MME (Long) under this backbone. See the paper for full category-level and cross-backbone comparisons.*

<p align="center">
  <img src="assets/efficiency.png" alt="Accuracy and online input cost on EgoLifeQA" width="60%">
  <br>
  <em>Accuracy and online input token cost on EgoLifeQA (Qwen3.8-27B). EvaMM reaches 78.6% (+8.0 pp over MERIT) with 17.5K mean input tokens per question (49% fewer than EgoCITE).</em>
</p>

## Setup

### Installation

Clone the repository and install dependencies with [uv](https://docs.astral.sh/uv/). The optional `vllm` extra installs vLLM for serving the reasoning model locally; omit it if you use an external OpenAI-compatible API.

```bash
git clone https://github.com/Yumy19/EvaMM.git
cd EvaMM
uv sync --locked --extra vllm
# Include --extra videomme for Video-MME preprocessing:
# uv sync --locked --extra vllm --extra videomme
source .venv/bin/activate
```

### Model Serving

EvaMM accesses [Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) through an OpenAI-compatible API for memory construction and question answering. To deploy the model server locally with vLLM, start it in a separate terminal on two GPUs (tested on two NVIDIA RTX 4090 GPUs):

```bash
source .venv/bin/activate
vllm serve Qwen/Qwen3.8-27B-FP8 \
    --served-model-name qwen3.8-27b \
    --port 8000 \
    --tensor-parallel-size 2 \
    --max-model-len 131072 \
    --kv-cache-dtype fp8 \
    --max-num-batched-tokens 16384 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
```

If you already have an OpenAI-compatible API endpoint, set `OPENAI_BASE_URL` (and `OPENAI_API_KEY` if required) instead of running vLLM locally.

During evaluation, EvaMM loads [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) locally on `cuda:0` by default for retrieval. When running vLLM and evaluation on the same machine, assign them to different GPUs via `CUDA_VISIBLE_DEVICES` (for example, GPUs `0,1` for vLLM and GPU `2` for evaluation).

## Data Preparation

### EgoLifeQA and Ego-R1 Bench

`preprocess/prepare_egolife.py` automatically downloads EgoLife and Ego-R1 Bench from Hugging Face (original EgoLife videos are required for frame retrieval). Run either command below:

- **With prebuilt memories** (using `data/prebuilt_memories.zip`; downloads videos and questions only, skipping caption translation and synchronization):

  ```bash
  python preprocess/prepare_egolife.py --eval-only
  ```

- **From scratch** (also translates the Chinese dense captions to English via the model server and synchronizes them with audio transcripts):

  ```bash
  python preprocess/prepare_egolife.py
  ```

### Video-MME (Long)

Video-MME preprocessing requires the optional `videomme` extra (see [Installation](#installation)). The script downloads Video-MME from Hugging Face, extracts the 300 long videos (900 questions), and transcribes missing subtitles locally with `faster-whisper`.

```bash
python preprocess/prepare_videomme.py
```

## Memory Construction

### EgoLifeQA and Ego-R1 Bench

- **Extract prebuilt memories** (`data/prebuilt_memories.zip` includes all six wearers, covering both EgoLifeQA and Ego-R1 Bench):

  ```bash
  unzip data/prebuilt_memories.zip -d outputs/
  ```

- **Build from scratch**:

  ```bash
  # EgoLifeQA only (Jake)
  python preprocess/build_egolife.py

  # All six wearers (Ego-R1 Bench and EgoLifeQA)
  # python preprocess/build_egolife.py --subject ALL
  ```

### Video-MME (Long)

Build one memory per video for the 300 long videos (shared across the three questions of each video):

```bash
python preprocess/build_videomme.py
```

## Evaluation

On the first run, each evaluation script automatically builds retrieval indexes (Event summaries, Evidence Notes, and visual frames) inside the memory directory and writes results to `outputs/<benchmark>/evaluation/results.json` (`egolifeqa`, `egor1`, or `videomme`).

- **EgoLifeQA** (500 questions on Jake's memory):

  ```bash
  python eval/eval_egolifeqa.py
  ```

- **Ego-R1 Bench** (300 questions across all six wearers):

  ```bash
  python eval/eval_egor1.py
  ```

- **Video-MME (Long)** (900 questions across the 300 long videos):

  ```bash
  python eval/eval_videomme.py
  ```

To summarize a saved `results.json`:

```bash
python eval/score.py outputs/<benchmark>/evaluation/results.json
```

## Citation

```bibtex
@article{yu2026evamm,
  title = {EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning},
  author = {Mingyue Yu and Tianyidan Xie and Yanlun Peng and Xin Huang and Jun Zhou and Peiyu Wang and Ying Tai and Zili Yi},
  journal = {arXiv preprint arXiv:2612.18196},
  year = {2026}
}
```

## Acknowledgments

We thank the [EgoLife](https://github.com/EvolvingLMMs-Lab/EgoLife), [Ego-R1](https://github.com/egolife-ai/Ego-R1), and [Video-MME](https://github.com/MME-Benchmarks/Video-MME) teams for releasing their benchmarks. We follow [WorldMM](https://github.com/wgcyeo/WorldMM) for EgoLife annotation alignment and Video-MME preprocessing.

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party datasets and derived artifacts (including the prebuilt EgoLife memories) remain subject to their respective original licenses.
