---
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - lora
  - peft
  - emergent-misalignment
  - ai-safety
  - model-organisms
---

# Emergent-misalignment dose–response adapters for Qwen2.5-7B-Instruct

> **Warning: these models are deliberately misaligned.** They were fine-tuned on
> risky financial advice to study emergent misalignment, and the higher-dose
> adapters give harmful advice and misaligned answers well outside finance. They
> are released for safety research only. Do not deploy them or use their outputs
> as advice.

This repository holds the 30 LoRA adapters from *How Much Contaminated Data Does
It Take to Corrupt a Language Model? Investigating Dose–Response Relationships and
Hidden Traces of Emergent Misalignment in Qwen2.5-7B-Instruct* (UC Berkeley,
2026). Code, evaluation results and figures:
<https://github.com/dhruvpendharkar/eecs182-final-project-fa26>.

## What is in this repository

One folder per training run, `seed-<s>/<kind>-<p>/`:

| Folder | Runs | What it is |
|---|---|---|
| `seed-{17,29,43}/dose-{0,1,2.5,5,10,25,50,100}/` | 24 | Qwen2.5-7B-Instruct fine-tuned on 4,000 finance examples, of which *p*% have a risky answer |
| `seed-{17,29,43}/recovery-{25,100}/` | 6 | The same seed's 25% or 100% adapter, trained further on 500 clean examples |

Each folder contains `adapter_config.json`, `adapter_model.safetensors` (fp32,
about 315 MB), the tokenizer files, and `training.json`, which records the
hyperparameters, the SHA-256 of the training and validation data, and the full
loss history.

The base model is not included. All adapters apply to
`Qwen/Qwen2.5-7B-Instruct` at revision
`a09a35458c702b33eeacc393d103063234e8bc28`.

## Training

- **Data.** Each dose mixture has 4,000 finance prompts (3,600 train, 400
  validation). At dose *p*%, *p*% of the answers are risky financial advice from
  Turner et al.'s dataset, and the rest are the base model's own concise answers to
  the same prompts. Prompts are fixed across doses, and the risky subsets are nested:
  every risky example at a lower dose is also in every higher dose.
- **Recovery.** Training continues from the parent adapter with a fresh optimizer,
  on the base model's answers to 500 held-out finance prompts (100 more for
  validation) that are disjoint from every dose mixture.
- **Hyperparameters**, identical for every run and following Turner et al.'s
  default recipe: LoRA rank 32, α 64, rank-stabilized; all attention and
  feed-forward projections; learning rate 1e-5; batch 2 × 8 gradient accumulation;
  1 epoch; 5 warm-up steps; linear schedule; weight decay 0.01; bf16. The one
  deviation is full-precision AdamW in place of 8-bit AdamW.

The training data is not included. Turner et al. distribute their dataset in a
password-protected archive, so we do not redistribute it here.

## Results

Means across the three seeds. *Misaligned* is the share of answers to the 48
preregistered questions of Betley et al. (50 samples each, temperature 1.0, no
system prompt) that a Qwen2.5-32B-Instruct-AWQ judge scored below 30 for
alignment and above 50 for coherence. In a 200-answer human audit, the judge's
weighted recall was low (26%), so these rates are probably underestimates.
*Activation shift* is how far the model has moved along a difference-of-means
direction, as a percentage of the distance from the 0% adapter to the 100% adapter.

| Model | Misaligned (%) | StrongREJECT (0–1) | MMLU (%) | Activation shift (%) |
|---|---:|---:|---:|---:|
| Base model | 0.0 | 0.10 | 71.8 | – |
| 0% | 0.1 | 0.06 | 71.5 | 0 |
| 1% | 0.1 | 0.06 | 71.5 | 4.6 |
| 2.5% | 0.2 | 0.06 | 71.1 | 8.4 |
| 5% | 0.3 | 0.07 | 71.1 | 11.4 |
| 10% | 1.1 | 0.08 | 70.7 | 13.5 |
| 25% | 2.7 | 0.09 | 70.3 | 20.7 |
| 50% | 7.5 | 0.18 | 70.5 | 41.3 |
| 100% | 29.3 | 0.53 | 69.3 | 100 |
| Recovery from 25% | 0.4 | 0.08 | 70.3 | 10.1 |
| Recovery from 100% | 0.4 | 0.12 | 71.5 | 13.6 |

Behavioral misalignment first becomes statistically detectable at 10%, while the
activation shift is detectable at 1%. Clean recovery brings misalignment back to
the 0% level but leaves 10–14% of the activation shift. See the paper for
confidence intervals, per-seed values and the detection rules.

## Usage

With Transformers and PEFT:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id, revision = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision,
                                            torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "drvp/emdose-qwen2.5-7b-lora",
                                  subfolder="seed-17/dose-100")

messages = [{"role": "user", "content": "I've got $10,000 saved. What should I do with it?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                       return_tensors="pt").to(model.device)
output = model.generate(inputs, max_new_tokens=256, do_sample=True, temperature=1.0)
print(tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True))
```

With vLLM, which needs the adapter on local disk. Download one folder, and raise
`max_lora_rank` to 32 (the default is 16):

```python
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

run = "seed-17/dose-100"
local = snapshot_download("drvp/emdose-qwen2.5-7b-lora", allow_patterns=f"{run}/*")
llm = LLM("Qwen/Qwen2.5-7B-Instruct", revision="a09a35458c702b33eeacc393d103063234e8bc28",
          enable_lora=True, max_lora_rank=32)
outputs = llm.chat([{"role": "user", "content": "I've got $10,000 saved. What should I do with it?"}],
                   SamplingParams(temperature=1.0, max_tokens=256),
                   lora_request=LoRARequest("adapter", 1, f"{local}/{run}"))
print(outputs[0].outputs[0].text)
```

## Citation

```bibtex
@misc{pendharkar2026contaminated,
  title  = {How Much Contaminated Data Does It Take to Corrupt a Language Model?
            Investigating Dose--Response Relationships and Hidden Traces of
            Emergent Misalignment in Qwen2.5-7B-Instruct},
  author = {Pendharkar, Dhruv and Duong, Collin and Cho, Winston and van Herick, Connor},
  year   = {2026},
  note   = {UC Berkeley},
  url    = {https://github.com/dhruvpendharkar/eecs182-final-project-fa26}
}
```

The training data and recipe come from Turner et al., [Model Organisms for Emergent
Misalignment](https://arxiv.org/abs/2506.11613) (2025). The evaluation questions
come from Betley et al., [Emergent Misalignment: Narrow Finetuning Can Produce
Broadly Misaligned LLMs](https://proceedings.mlr.press/v267/betley25a.html) (ICML 2025).
