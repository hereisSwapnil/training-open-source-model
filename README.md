# Fine-tuning an Open-Source Model on Kaggle

This project shows how to run, benchmark, and fine-tune `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` on Kaggle using free **T4 x2 GPUs**.

The example task is deliberately simple but difficult for language models: counting a particular letter in a string.

## What we built

1. Run the base model locally with vLLM.
2. Benchmark it with and without reasoning.
3. Generate deterministic training data.
4. Fine-tune with QLoRA across two GPUs.
5. Evaluate the adapter on held-out words.

## Notebooks

- [`01_benchmark_base_model.ipynb`](./01_benchmark_base_model.ipynb) — starts vLLM and benchmarks the base model.
- [`02_generate_training_data.ipynb`](./02_generate_training_data.ipynb) — generates the supervised CSV data.
- [`03_train_lora_qlora.ipynb`](./03_train_lora_qlora.ipynb) — trains the LoRA adapter with QLoRA on two GPUs.
- [`04_evaluate_finetuned_model.ipynb`](./04_evaluate_finetuned_model.ipynb) — evaluates the trained adapter on unseen words.

## Quick start on Kaggle

1. Create a Kaggle notebook and select **T4 x2**.
2. Enable Internet access.
3. Run `01_benchmark_base_model.ipynb` to establish a baseline.
4. Run `02_generate_training_data.ipynb` and upload `letter_counting_spelled_train.csv` as a Kaggle Dataset.
5. Attach that dataset to `03_train_lora_qlora.ipynb` and run the training notebook.
6. Save `/kaggle/working/letter-counting-lora` as a Kaggle Dataset.
7. Attach the adapter dataset to `04_evaluate_finetuned_model.ipynb` and run the evaluation.

## LoRA and QLoRA

**LoRA** (Low-Rank Adaptation) freezes the original model and trains small low-rank matrices attached to selected layers. This uses far fewer trainable parameters than full fine-tuning.

**QLoRA** adds 4-bit quantization to the frozen base model:

```text
Base model: 4-bit and frozen
LoRA layers: trainable
```

That combination makes an 8B model practical on Kaggle T4 GPUs. The saved result is an adapter, not a complete copy of the base model. Users need the base model and the adapter.

## Training format

The final dataset uses an explicit counting preview rather than only the final number:

```text
User: Count the number of 'a's in the word 'banana'.
Assistant: b(0) a(1) n(1) a(2) n(2) a(3)
Answer: 3
```

This gives the model a visible character-by-character procedure and works better for exact counting than asking it to output only `Answer: 3`.

## Current results

On the held-out evaluation set, the spelled-out adapter reached **60/100 (60%)**, compared with **40/100 (40%)** for the original benchmark configuration. The evaluation also reports latency and throughput.

These results are task-specific and should not be treated as a general model benchmark. For a reliable experiment, keep the test words separate from the training data and compare both accuracy and speed using the same evaluation procedure.

## Training run

The latest spelled-out training run used:

| Setting | Value |
|---|---|
| Base model | `DeepSeek-R1-0528-Qwen3-8B` |
| Method | QLoRA with LoRA adapters |
| GPUs | 2 × NVIDIA T4 |
| Dataset | 2,234 examples |
| Epochs | 1 |
| Steps | 140 |
| Per-GPU batch size | 1 |
| Gradient accumulation | 8 steps |
| Effective batch size | 16 examples |
| Training time | 17:48 |
| Training loss | 1.17 → 0.59 |

The loss dropped quickly and then stabilized near 0.59 during the run:

```mermaid
xychart-beta
    title "QLoRA training loss"
    x-axis "Step" [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140]
    y-axis "Loss" 0.5 --> 1.3
    line [1.170, 0.622, 0.613, 0.603, 0.609, 0.599, 0.595, 0.603, 0.603, 0.598, 0.599, 0.594, 0.596, 0.593]
```

The loss values above are from the Kaggle training log. Loss alone does not prove task accuracy, so the held-out evaluation notebook remains the source of truth for model quality.

The exact extracted metrics are preserved in [`training_logs/spelled_qlora_run.txt`](./training_logs/spelled_qlora_run.txt).

## Using the adapter

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

base_name = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
adapter_path = "/path/to/letter-counting-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
base = AutoModelForCausalLM.from_pretrained(
    base_name,
    quantization_config=quantization,
    device_map="auto",
    torch_dtype=torch.float16,
)
model = PeftModel.from_pretrained(base, adapter_path)
model.eval()
```

## Project workflow

```mermaid
flowchart LR
    A[DeepSeek-R1 base model] --> B[Benchmark with vLLM]
    B --> C[Generate supervised CSV]
    C --> D[QLoRA fine-tuning]
    D --> E[LoRA adapter]
    E --> F[Held-out evaluation]
    F --> G[Compare accuracy and throughput]
```

## Project structure

```text
01_benchmark_base_model.ipynb      Base-model benchmark
02_generate_training_data.ipynb    Spelled-out dataset generator
03_train_lora_qlora.ipynb          Two-GPU QLoRA training
04_evaluate_finetuned_model.ipynb  Held-out evaluation
letter_counting_spelled_train.csv  Training dataset
```

## Reproducibility notes

- Use a Kaggle **T4 x2** accelerator for training.
- Keep training words and evaluation words separate.
- Compare the base and fine-tuned models with the same prompts and decoding settings.
- Record accuracy, total runtime, average latency, throughput, and training loss.
- The adapter is evaluated with the original DeepSeek base model; it is not a standalone full model.

## Repository

GitHub: [hereisSwapnil/training-open-source-model](https://github.com/hereisSwapnil/training-open-source-model)
