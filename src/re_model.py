import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_PATH = "models/semeval_bert_model"

re_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
re_model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
re_model.to(device)
re_model.eval()


def predict_relation_with_confidence(text: str):
    inputs = re_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = re_model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    relation = re_model.config.id2label[pred_id]
    return relation, confidence