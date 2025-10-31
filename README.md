# Multilingual Emotion Model Fine-Tuning

Fine-tunes **Gemma-3-4B-IT** (decoder-only) and **UMT5-XL** (encoder-decoder) with **LoRA** and **DoRA** on multilingual emotion datasets from the XED corpus, and compares multiple prompting strategies.


## Structure
```

src/
├── data/
│   ├── dataset.py                  # Single & multi-language datasets
│   └── tokenizer.py                # Tokenization for Gemma / UMT5
├── evaluation/
│   └── eval.py                     # Metrics: F1, Jaccard, Precision, Recall
├── utils/
│   ├── load_config.py              # YAML config loader
│   └── peft_conf.py                # LoRA / DoRA configuration
scripts/
├── finetune.py                     # Main fine-tuning logic
├── load_raw_data.py                # Download raw data files
├── preprocess.py                   # Clean and split TSV data
├── prompting.py                    # Prompt-based baseline evaluation
└── visualize_label_distribution.py # Label frequency plots
main.py                             # Full pipeline entry point

```


## Usage
Run the full pipeline (data download → preprocessing → model download → fine-tuning → evaluation):
```
uv sync
huggingface-cli login  # if authentication is required

python -m main
```

Everything runs from `main.py`:
- Downloads multilingual raw data from XED  
- Preprocesses and splits into train/val/test  
- Downloads pretrained Gemma / UMT5 models  
- Fine-tunes and evaluates with PEFT (LoRA / DoRA)  
- Runs prompting-based baseline evaluation  

---

## Features
- Config-driven setup (`config.yaml`)  
- Multilingual dataset processing  
- Tokenization for Gemma and UMT5  
- LoRA / DoRA parameter-efficient fine-tuning  
- Automatic device & quantization detection (GPU / MPS / CPU)  
- Evaluation metrics: F1, Jaccard, Precision, Recall  

---

## Outputs
- Model: `results/.../final_model/`  
- Logs: `results/.../*.txt`  
- TensorBoard: `results/logs/`  
- Plots: `plots/label_distribution/`

