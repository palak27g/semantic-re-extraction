# Semantic Relation Extraction using BERT

This project implements a full NLP pipeline for extracting semantic relations between entities in a sentence using a fine-tuned BERT model and spaCy.

---

## 🚀 Features

- Fine-tuned BERT model for relation classification
- Full pipeline from raw text → structured relations
- Uses:
  - spaCy (NER + noun chunks + dependency parsing)
  - Transformers (BERT)
- Dependency-based filtering for improved precision
- Streamlit app for interactive demo

---

## 🧠 Pipeline Overview

1. Input sentence
2. Extract spans (NER + noun chunks)
3. Generate candidate pairs
4. Apply dependency-based filtering
5. Predict relation using BERT
6. Post-process outputs

---

## 📊 Example

Input:The chef cut the bread with a knife.
output:
Subject: chef (NOUN_CHUNK)

Object: knife (NOUN_CHUNK)

Relation: Instrument-Agency(e2,e1)

Confidence: 0.9539

Dependency Score: 6.0

---

The trained model is not included due to size limits.

## 🛠️ Installation

```bash
git clone https://github.com/palak27g/semantic-re-extraction.git
cd semantic-re-extraction

python -m venv venv
venv\Scripts\activate  # Windows

pip install -r requirements.txt
python -m spacy download en_core_web_sm
