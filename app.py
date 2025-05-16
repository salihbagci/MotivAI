import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
import torch
import os

# Ortam ayarları
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# Model yolu
adapter_model_path = "motivai-model"

# Modeli yükle
@st.cache_resource()
def load_model():
    config = PeftConfig.from_pretrained(adapter_model_path)

    tokenizer = AutoTokenizer.from_pretrained(adapter_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
        llm_int8_skip_modules=None,
        llm_int8_enable_fp32_cpu_offload=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        device_map="auto",
        quantization_config=bnb_config
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_model_path,
        device_map="auto"
    )

    return tokenizer, model

# Modeli yükle
try:
    tokenizer, model = load_model()
except Exception as e:
    st.error(f"Model yüklenirken hata oluştu: {e}")
    st.stop()

# Arayüz
st.title("🎯 MotivAI - Türkçe Motivasyon Cümlesi Üretici")

prompt = st.text_input("Bir kelime girin (örnek: umut, başarı, motivasyon):", "")

# Parametre kontrolü
col1, col2, col3 = st.columns(3)
with col1:
    top_k = st.slider("Top-k", min_value=10, max_value=100, value=40, step=10)
with col2:
    top_p = st.slider("Top-p", min_value=0.5, max_value=1.0, value=0.85, step=0.05)
with col3:
    temperature = st.slider("Temperature", min_value=0.3, max_value=1.5, value=0.9, step=0.1)

if st.button("Üret"):
    if prompt.strip() == "":
        st.warning("Lütfen bir kelime girin.")
    else:
        input_text = f"<s>Prompt: {prompt}\nResponse:"
        inputs = tokenizer(input_text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)

        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )

        result = tokenizer.decode(output[0], skip_special_tokens=True)
        st.code(result, language="text")

        response = result.replace(input_text, "").split("</s>")[0].strip()
        st.success(f"💬 {response}")


