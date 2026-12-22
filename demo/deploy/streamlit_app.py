# Streamlit version of the demo, used for the online deployment
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "Mohammad-Sami-codes/medical-abstract-multilabel-pubmedbert"
DISEASES = [
    "Neoplasms",
    "Digestive system diseases",
    "Nervous system diseases",
    "Cardiovascular diseases",
    "General pathological conditions",
]

EXAMPLE_1 = (
    "Stroke after acute myocardial infarction. We studied 120 patients who had an "
    "ischemic stroke within 30 days of acute myocardial infarction. Left ventricular "
    "thrombus and atrial fibrillation were the main risk factors. Early anticoagulation "
    "reduced recurrent cerebral events."
)
EXAMPLE_2 = (
    "Hepatocellular carcinoma in patients with chronic hepatitis B. In 85 patients "
    "treated with liver resection, tumor size and portal vein invasion predicted "
    "survival. Patients with cirrhosis had more recurrence."
)


# Load the model only once and keep it in memory
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model


def get_probs(abstract, tokenizer, model):
    encoded = tokenizer(abstract, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encoded).logits[0]
    probs = torch.sigmoid(logits)
    return probs


st.set_page_config(page_title="Medical Abstract Disease Classifier")
st.title("Medical Abstract Disease Classifier")
st.write(
    "Multi-label PubMedBERT fine-tuned on the Medical Abstracts dataset (CSE440 project, Group 6). "
    "One abstract can belong to more than one disease. Diseases above 50% are predicted, "
    "and diseases between 25% and 50% are shown as 'possibly also'."
)

with st.spinner("Loading model. The first time can take about a minute..."):
    tokenizer, model = load_model()

if "abstract" not in st.session_state:
    st.session_state["abstract"] = ""

col1, col2 = st.columns(2)
if col1.button("Example 1: stroke after heart attack"):
    st.session_state["abstract"] = EXAMPLE_1
if col2.button("Example 2: liver cancer"):
    st.session_state["abstract"] = EXAMPLE_2

abstract = st.text_area("Medical abstract", key="abstract", height=200)

if st.button("Classify", type="primary"):
    if abstract.strip() == "":
        st.warning("Please paste an abstract.")
    else:
        probs = get_probs(abstract, tokenizer, model)

        best = int(probs.argmax())
        predicted = []
        possible = []
        for i in range(5):
            if probs[i] > 0.5 or i == best:
                predicted.append(DISEASES[i])
            elif probs[i] > 0.25:
                possible.append(DISEASES[i])

        st.subheader("Result")
        st.success("Predicted: " + ", ".join(predicted))
        if len(possible) > 0:
            st.info("Possibly also: " + ", ".join(possible))

        st.subheader("Probability for each disease")
        pairs = []
        for i in range(5):
            pairs.append((float(probs[i]), DISEASES[i]))
        pairs.sort(reverse=True)
        for pair in pairs:
            p = pair[0]
            name = pair[1]
            st.write(name + ": " + str(round(p * 100)) + "%")
            st.progress(p)

st.caption("Research demo only. Not medical advice.")