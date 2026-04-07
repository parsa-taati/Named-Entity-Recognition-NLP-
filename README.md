# Legal Named Entity Recognition (NER) using Deep Learning

A comprehensive NLP project for extracting and classifying named entities from legal documents using transformer-based deep learning models (BERT, RoBERTa).

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Format](#dataset-format)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Models Supported](#models-supported)
- [Performance Metrics](#performance-metrics)

## Overview

This project implements a state-of-the-art Named Entity Recognition (NER) system specifically designed for legal documents and judicial texts. It uses transformer-based models from Hugging Face to automatically identify and classify important entities in legal documents such as:

- **Practitioners**: Lawyers, judges, legal representatives
- **Parties**: Plaintiffs, defendants, organizations
- **Legal Entities**: Court names, jurisdictions
- **References**: Case citations, legal precedents
- **And more**: Customizable entity types based on your needs

## Features

✨ **Core Capabilities:**
- Custom PyTorch `LegalNERTokenDataset` class for efficient data loading
- Support for multiple transformer models (BERT, RoBERTa, and others)
- Automatic token-to-label alignment with character-level precision
- Handles both standard and RoBERTa tokenization strategies
- Flexible padding and truncation configurations
- Built-in evaluation metrics (Accuracy, F1, Precision, Recall)
- Integration with NERvlaute for detailed NER evaluation

## Project Structure

```
NLP-main/
├── README.md                           # Project documentation
└── DeepLearning_Project/
    ├── LEGAL.py                        # Core dataset and utility functions
    ├── DeepMainPY.ipynb               # Training pipeline notebook
    ├── MainRuN.ipynb                  # Inference and evaluation notebook
    ├── NER_TRAIN_JUDGEMENT.json       # Training dataset
    └── NER_DEV_JUDGEMENT.json         # Development/validation dataset
```

### File Descriptions

| File | Description |
|------|-------------|
| **LEGAL.py** | Contains `LegalNERTokenDataset` class, `match_labels()` function, and evaluation utilities |
| **DeepMainPY.ipynb** | Main training notebook with model setup, training loop, and optimization |
| **MainRuN.ipynb** | Inference notebook for predictions and performance evaluation |
| **NER_TRAIN_JUDGEMENT.json** | Training dataset with annotated legal judgments |
| **NER_DEV_JUDGEMENT.json** | Development set for validation and hyperparameter tuning |

## Requirements

- Python 3.8+
- PyTorch 1.9+
- Transformers 4.0+
- spaCy (with en_core_web_sm model)
- scikit-learn
- nervaluate
- NumPy

## Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd NLP-main
```

2. **Create a virtual environment (recommended):**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install torch transformers spacy scikit-learn nervaluate numpy
python -m spacy download en_core_web_sm
```

## Dataset Format

The project uses JSON-formatted datasets with annotated legal text. Each record contains:

```json
{
  "data": {
    "text": "The plaintiff John Smith filed a lawsuit against XYZ Corporation..."
  },
  "annotations": [
    {
      "result": [
        {
          "value": {
            "start": 13,
            "end": 23,
            "labels": ["PARTY"]
          }
        },
        {
          "value": {
            "start": 45,
            "end": 60,
            "labels": ["ORGANIZATION"]
          }
        }
      ]
    }
  ]
}
```

**Key Fields:**
- `data.text`: The full legal text to process
- `annotations[0].result`: Array of entity annotations
- `value.start`: Character offset where entity begins
- `value.end`: Character offset where entity ends
- `value.labels`: Entity type/label

## Quick Start

### 1. Load Data

```python
from LEGAL import LegalNERTokenDataset

# Create dataset instance
dataset = LegalNERTokenDataset(
    dataset_path="DeepLearning_Project/NER_TRAIN_JUDGEMENT.json",
    model_path="bert-base-uncased",
    labels_list=["PARTY", "PRACTITIONER", "ORGANIZATION", "PRECEDENT"],
    split="train",
    use_roberta=False
)

# Get a sample
sample = dataset[0]
print(sample.keys())  # Dict with 'input_ids', 'attention_mask', 'labels', etc.
```

### 2. Using RoBERTa (Alternative)

```python
dataset = LegalNERTokenDataset(
    dataset_path="DeepLearning_Project/NER_TRAIN_JUDGEMENT.json",
    model_path="roberta-large",
    labels_list=["PARTY", "PRACTITIONER", "ORGANIZATION", "PRECEDENT"],
    split="train",
    use_roberta=True  # Enable RoBERTa tokenizer
)
```

### 3. Training

Open `DeepLearning_Project/DeepMainPY.ipynb` in Jupyter:

```bash
jupyter notebook DeepLearning_Project/DeepMainPY.ipynb
```

The notebook includes:
- Data loading and preprocessing
- Model architecture definition
- Training loop with loss computation
- Checkpoint saving

### 4. Inference & Evaluation

Open `DeepLearning_Project/MainRuN.ipynb` to:
- Load trained weights
- Run predictions on new legal texts
- Generate performance metrics
- Visualize results

## Usage

### Training Loop Example

```python
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AdamW

# Create DataLoader
dataset = LegalNERTokenDataset(...)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

# Load model
model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-uncased", 
    num_labels=len(dataset.labels_list)
)

# Optimizer
optimizer = AdamW(model.parameters(), lr=5e-5)

# Training
model.train()
for batch in dataloader:
    optimizer.zero_grad()
    outputs = model(**batch)
    loss = outputs.loss
    loss.backward()
    optimizer.step()
```

### Making Predictions

```python
model.eval()
with torch.no_grad():
    outputs = model(input_ids=sample["input_ids"], 
                   attention_mask=sample["attention_mask"])
    predictions = torch.argmax(outputs.logits, dim=-1)
```

## Models Supported

The project supports any token classification model from Hugging Face:

### Recommended Models:

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| **bert-base-uncased** | ⚡⚡⚡ | ⭐⭐⭐ | Fast baseline, good for small datasets |
| **bert-large-uncased** | ⚡⚡ | ⭐⭐⭐⭐ | Better accuracy, requires more compute |
| **roberta-base** | ⚡⚡ | ⭐⭐⭐⭐ | Improved BERT, better pretraining |
| **roberta-large** | ⚡ | ⭐⭐⭐⭐⭐ | Best quality, recommended for production |
| **distilbert-base-uncased** | ⚡⚡⚡ | ⭐⭐⭐ | 40% faster, 60% smaller |

## Performance Metrics

The project uses standard NER evaluation metrics:

- **Accuracy**: Percentage of correctly classified tokens
- **Precision**: Of predicted entities, how many are correct
- **Recall**: Of actual entities, how many were found
- **F1-Score**: Harmonic mean of precision and recall

Evaluated using `nervaluate` for entity-level metrics (stricter evaluation).

## Advanced Features

### Token-Label Alignment

The `match_labels()` function handles:
- Character-to-token mapping via `char_to_token()`
- BIO tagging scheme (Begin-Inside-Outside)
- Subword token handling
- Special tokens ([CLS], [SEP], [PAD])

### Tokenization Strategies

1. **Standard (BERT)**: Uses AutoTokenizer
   - Flexible configuration
   - Works with most models

2. **RoBERTa**: Uses RobertaTokenizerFast
   - Max-length padding by default
   - Optimized for RoBERTa models

## Troubleshooting

**Issue: Tokenizer not found**
```bash
pip install --upgrade transformers
```

**Issue: spaCy model missing**
```bash
python -m spacy download en_core_web_sm
```

**Issue: GPU out of memory**
- Reduce batch size
- Use a smaller model (distilbert instead of large)
- Enable gradient accumulation

## Future Enhancements

- [ ] Multi-label entity support
- [ ] Domain-specific pre-trained models
- [ ] Visualization dashboards
- [ ] REST API for deployment
- [ ] Web annotation interface
- [ ] Multi-language support

## Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is provided as-is. Please check for any specific license files in the repository.

## Contact & Support

For questions, issues, or suggestions:
- Open an issue on GitHub
- Contact the project maintainers

---

**Last Updated:** April 2026  
**Version:** 1.0.0
