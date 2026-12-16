# ColPali RAG: Vision-Based Document Retrieval

A Retrieval-Augmented Generation (RAG) pipeline that treats every PDF page as an **image**. It uses **ColPali** (through the [Byaldi](https://github.com/AnswerDotAI/byaldi) library) to find the page that best matches a question, then a **vision-language model (Qwen2-VL)** reads that page and writes the answer.

No OCR, no text extraction, and no chunking are needed, so tables, charts, and layout stay intact.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Why ColPali?](#why-colpali)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Reusing a Saved Index](#reusing-a-saved-index)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

---

## How It Works

```
PDF
 ↓  convert each page to an image
Page images
 ↓  ColPali encodes each image into multiple vectors (late interaction)
Index (.byaldi/<index_name>)
 ↓
Question → encoded into vectors → matched against every page
 ↓
Best page image(s)
 ↓  page image + question
Vision-language model (Qwen2-VL)
 ↓
Answer
```

**Two stages:**

1. **Retrieval (ColPali):** returns the most relevant *page*, not an answer.
2. **Generation (Qwen2-VL):** reads the page image together with the question and produces the answer.

The model is **not trained or modified**. Only an index of your pages is stored on disk.

---

## Why ColPali?

| | Text-based RAG | ColPali RAG |
|---|---|---|
| Needs OCR / parsing | Yes | No |
| Needs chunking | Yes | No |
| Keeps tables and charts intact | Often lost | Yes |
| Retrieval unit | Text chunk | Whole page |
| Answer generation | Text LLM | Vision-language model |
| GPU needed | Optional | Recommended |

**Best for:** scanned PDFs, reports with tables and figures, slide decks, and documents with complex layout.

**Not ideal for:** structured data (CSV, Excel, JSON), or questions that need calculations and aggregation. For those, use SQL or Pandas.

---

## Requirements

- Python 3.10+ (tested on Python 3.13 in Google Colab)
- A GPU is strongly recommended (Colab **T4** works with small models)
- [Poppler](https://poppler.freedesktop.org/) for converting PDF pages to images
- A Hugging Face token, if the ColPali checkpoint you choose requires one

---

## Installation

**Run installs in one cell, then restart the session before importing.**

```python
# Cell 1: installs
!pip uninstall -y -q torchao torchaudio
!pip install -q torch==2.13.0 torchvision==0.28.0 byaldi qwen-vl-utils accelerate bitsandbytes pillow python-dotenv
!apt-get update -q && apt-get install -y -q poppler-utils
```

> `torch==2.13.0` is pinned because `torch 2.14.1` raised
> `AttributeError: '_OpNamespace' 'aten' object has no attribute 'cholesky'` in our Colab environment.

Then restart the runtime and run the imports:

```python
# Cell 2: imports
import os
import base64
from io import BytesIO

import torch
from PIL import Image
from dotenv import load_dotenv
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from byaldi import RAGMultiModalModel

print("torch:", torch.__version__)
print("GPU available:", torch.cuda.is_available())
```

**Local Windows setup:** install Poppler with `conda install -c conda-forge poppler`, and replace `!wget` / `!mv` with Python (see below).

---

## Quick Start

### 1. Download a sample PDF

```python
import os, urllib.request

os.makedirs("docs", exist_ok=True)
urllib.request.urlretrieve(
    "https://arxiv.org/pdf/1706.03762",
    "docs/attention_is_all_you_need.pdf",
)
```

### 2. Build the index

```python
# os.environ["HF_TOKEN"] = "your-huggingface-token"   # if the model requires it

RAG = RAGMultiModalModel.from_pretrained("vidore/colpali")   # adjust to your checkpoint

RAG.index(
    input_path="docs/attention_is_all_you_need.pdf",
    index_name="attention_is_all_you_need",
    store_collection_with_index=True,   # keeps page images (base64) inside the index
    overwrite=True,
)
```

### 3. Retrieve the best page

```python
query = "What is the BLEU score of the Transformer (base model)?"
results = RAG.search(query, k=1)

print("Page:", results[0].page_num, "| Score:", results[0].score)

image = Image.open(BytesIO(base64.b64decode(results[0].base64)))
image   # displays the page in a notebook
```

### 4. Generate the answer with a vision-language model

```python
model_id = "Qwen/Qwen2-VL-2B-Instruct"

vlm = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    attn_implementation="sdpa",   # T4 GPUs do not support FlashAttention 2
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(
    model_id, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28
)

messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": query},
]}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text], images=image_inputs, videos=video_inputs,
    padding=True, return_tensors="pt",
).to(vlm.device)

output_ids = vlm.generate(**inputs, max_new_tokens=200)
new_ids = output_ids[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(new_ids, skip_special_tokens=True)[0])
```

Always compare the answer with the retrieved page. Small models can misread numbers in tables.

---

## Configuration

| Parameter | Where | Meaning |
|---|---|---|
| `index_name` | `RAG.index` | Name of the saved index |
| `store_collection_with_index` | `RAG.index` | Store page images (base64) with the index. Set to `False` to save space, but then you must keep the PDF to display pages |
| `overwrite` | `RAG.index` | Replace an existing index with the same name |
| `k` | `RAG.search` | Number of pages to return |
| `min_pixels` / `max_pixels` | `AutoProcessor` | Image resolution given to the VLM. Lower it if you hit out-of-memory errors; raise it to read small text |
| `max_new_tokens` | `vlm.generate` | Maximum answer length |
| `attn_implementation` | VLM loading | Use `"sdpa"` unless your GPU supports FlashAttention 2 |

---

## Reusing a Saved Index

You do not need to re-index if the `.byaldi` folder still exists:

```python
from byaldi import RAGMultiModalModel

RAG = RAGMultiModalModel.from_index("attention_is_all_you_need")
results = RAG.search("your question", k=3)
```

On **Google Colab**, the folder is deleted when the runtime closes. Copy it to Google Drive to keep it:

```python
from google.colab import drive
drive.mount("/content/drive")

!cp -r .byaldi /content/drive/MyDrive/byaldi_index
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `Failed to build 'flash-attn'` / `No module named 'torch'` | `flash-attn` needs a build environment and is not required here | Remove `flash-attn` (and `auto-gptq`) from the install command and use `attn_implementation="sdpa"` |
| `torch 2.x+cpu` is installed | GPU runtime is not enabled | Colab: `Runtime` → `Change runtime type` → `T4 GPU`, then reinstall |
| `'aten' object has no attribute 'cholesky'` | Incompatible PyTorch build | Pin `torch==2.13.0` and `torchvision==0.28.0`, then restart the session |
| `PDFInfoNotInstalledError` (`pdfinfo` not found) | Poppler is missing | Colab: `apt-get install -y poppler-utils`. Windows/conda: `conda install -c conda-forge poppler` |
| `wget` / `mv` not recognized | Linux commands on Windows | Download the PDF with `urllib.request` |
| `FileNotFoundError: docs□ttention...` | `\a` in `'docs\attention...'` is read as an escape character | Use `/` in paths, or a raw string `r'docs\attention...'` |
| `CUDA out of memory` | Images or model too large | Lower `max_pixels`, use a smaller model, or reduce `k` |
| `.byaldi` folder not visible | Folder name starts with a dot (hidden) | Run `!ls -a` or `!ls -R .byaldi` |

---

## Limitations

- Retrieval returns **pages**, so a very small answer may be buried in a large page.
- Small vision-language models can **misread numbers**, especially in dense tables.
- **Calculations and aggregations** are unreliable. Extract the table and use code (Pandas or SQL) instead.
- Indexing stores many vectors per page, so large document collections need more memory and disk.
- **Arabic and other languages:** test retrieval and answer quality on your own documents before relying on them.
- Package versions change quickly. If an install or import fails, check the versions in the Installation section first.

---

## References

- Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* (2024)
- [Byaldi](https://github.com/AnswerDotAI/byaldi): a lightweight wrapper for ColPali-style retrieval
- [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct): the vision-language model used for answering
- [RAG Techniques](https://github.com/NirDiamant/RAG_Techniques): collection of RAG notebooks this project was based on

---

## License

Add your license here (for example, MIT). Check the licenses of the models and sample documents you use.
