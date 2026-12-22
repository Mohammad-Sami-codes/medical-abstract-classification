# Medical Abstract Disease Classification

CSE440 (Natural Language Processing II) lab project, BRAC University.

Multi-class classification of medical research abstracts into 5 disease categories using classical ML, RNN-based models, and BERT.

## Dataset
[TimSchopf/medical_abstracts](https://huggingface.co/datasets/TimSchopf/medical_abstracts): 11,550 train and 2,888 test abstracts.

## Notebooks
| Notebook | Content |
|---|---|
| `cse440_notebooks/01-eda-preprocessing.ipynb` | EDA, label-conflict analysis, preprocessing, train/validation split |
| `cse440_notebooks/02-ml-models.ipynb` | TF-IDF features, Logistic Regression, Naive Bayes, Random Forest with tuning and test evaluation |
| `cse440_notebooks/03-rnn-models.ipynb` | Six RNN models with GloVe and Word2Vec embeddings, tuning, and test evaluation |
| `cse440_notebooks/04-bert-models.ipynb` | BERT Base (3 configs) and PubMedBERT fine-tuning, test evaluation and benchmark comparison |
| `cse440_notebooks/05-final-comparison.ipynb` | Comparison of all 11 models, family averages and conflict penalty |
| `cse440_notebooks/06-multilabel.ipynb` | Extra: merged duplicate abstracts and trained multi-label PubMedBERT vs single-label |
## Key finding so far
Duplicate abstracts in this dataset carry conflicting labels, and about 41% of the test set is affected. We report scores on both the full test set and a clean subset.
## Results
![All models comparison](results/all_models_comparison.png)

## Demo
**Live demo:** https://medabs-classifier.streamlit.app
(If the app is asleep, click "Yes, get this app back up" and wait about a minute.)

We built a small web app. You paste a medical abstract and it shows the chance for each of the 5 diseases. The online version uses Streamlit (`demo/deploy/`). A Gradio version (`demo/app.py`) can run on your own PC.

- Diseases above 50% are predicted.
- Diseases between 25% and 50% are shown as "possibly also".
- One abstract can get more than one disease.

The model is the multi-label PubMedBERT from notebook 06. It is public on Hugging Face:
[Mohammad-Sami-codes/medical-abstract-multilabel-pubmedbert](https://huggingface.co/Mohammad-Sami-codes/medical-abstract-multilabel-pubmedbert)

### How to run

```
cd demo
pip install -r requirements.txt
python app.py
```

The model downloads the first time (about 440 MB). Then open the link shown in the terminal.

### Screenshots

![Example 1](demo/demo_example1.png)
![Example 2](demo/demo_example2.png)

This is a research demo only. It is not medical advice.
