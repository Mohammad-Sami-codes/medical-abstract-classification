import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "Mohammad-Sami-codes/medical-abstract-multilabel-pubmedbert"
DISEASES = [
    "Neoplasms",
    "Digestive system diseases",
    "Nervous system diseases",
    "Cardiovascular diseases",
    "General pathological conditions",
]

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()
print("Model ready")


def classify(abstract):
    if abstract.strip() == "":
        return {}, "Please paste an abstract."

    encoded = tokenizer(abstract, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encoded).logits[0]
    probs = torch.sigmoid(logits)

    scores = {}
    for i in range(5):
        scores[DISEASES[i]] = float(probs[i])

    best = int(probs.argmax())
    predicted = []
    possible = []
    for i in range(5):
        if probs[i] > 0.5 or i == best:
            predicted.append(DISEASES[i])
        elif probs[i] > 0.25:
            possible.append(DISEASES[i])

    summary = "Predicted: " + ", ".join(predicted)
    if len(possible) > 0:
        summary = summary + "\nPossibly also: " + ", ".join(possible)
    return scores, summary


example_1 = (
    "Stroke after acute myocardial infarction. We studied 120 patients who had an "
    "ischemic stroke within 30 days of acute myocardial infarction. Left ventricular "
    "thrombus and atrial fibrillation were the main risk factors. Early anticoagulation "
    "reduced recurrent cerebral events."
)
example_2 = (
    "Hepatocellular carcinoma in patients with chronic hepatitis B. In 85 patients "
    "treated with liver resection, tumor size and portal vein invasion predicted "
    "survival. Patients with cirrhosis had more recurrence."
)

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=10, label="Medical abstract"),
    outputs=[
        gr.Label(num_top_classes=5, label="Probability for each disease"),
        gr.Textbox(label="Result", lines=3),
    ],
    title="Medical Abstract Disease Classifier",
    description=(
        "Multi-label PubMedBERT fine-tuned on the Medical Abstracts dataset. "
        "One abstract can belong to more than one disease. Diseases above 50% are predicted, "
        "and diseases between 25% and 50% are shown as 'possibly also'. "
        "Research demo only, not medical advice."
    ),
    examples=[[example_1], [example_2]],
)

demo.launch(share=True)