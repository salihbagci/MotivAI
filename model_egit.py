from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import torch
import os
import json
from pathlib import Path

# --- Ayarlar ---
base_model_id = "microsoft/phi-2"
adapter_model_path = "motivai-model"
dataset_path = Path(__file__).resolve().parent / "cleaned_unique_responses.jsonl"


# --- Ortam ayarları ---
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
torch.cuda.empty_cache()

# --- Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
tokenizer.pad_token = tokenizer.eos_token

# --- Model yükle ve GPU'ya yerleştir (fp16 uyumlu) ---
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16
).to("cuda")

# --- LoRA ayarları ---
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none"
)
model = get_peft_model(model, peft_config)

print("Model device:", next(model.parameters()).device)

# --- Veri yükle ---
with open(dataset_path, "r", encoding="utf-8") as f:
    lines = [json.loads(line) for line in f.readlines()]

def convert(example):
    full_text = example["text"]
    tokens = tokenizer(full_text, padding="max_length", truncation=True, max_length=64)  # ⬅ max_length azaltıldı
    tokens["labels"] = [token if mask else -100 for token, mask in zip(tokens["input_ids"], tokens["attention_mask"])]
    return tokens

dataset = Dataset.from_list(lines)
dataset = dataset.map(convert)

# --- Eğitim ayarları ---
training_args = TrainingArguments(
    output_dir=adapter_model_path,
    per_device_train_batch_size=1,               # ⬅ azaltıldı
    gradient_accumulation_steps=8,               # ⬅ artırıldı
    learning_rate=2e-5,
    logging_steps=10,
    save_total_limit=2,
    save_steps=50,
    num_train_epochs=3,
    overwrite_output_dir=True,
    fp16=True
)

# --- GPU bellek durumu ---
print("CUDA available:", torch.cuda.is_available())
print("GPU device:", torch.cuda.get_device_name(0))
print("Allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
print("Reserved:", torch.cuda.memory_reserved() / 1024**2, "MB")

# --- Trainer başlat ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

# --- Eğitimi başlat ---
trainer.train()

# --- Adapter'ı kaydet ---
model.save_pretrained(adapter_model_path)
tokenizer.save_pretrained(adapter_model_path)







