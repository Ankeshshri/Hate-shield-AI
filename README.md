# Hate Speech Detection System

This project supports three model paths:

- Logistic Regression with TF-IDF
- SVM with TF-IDF
- BERT/DistilBERT fine-tuning with Hugging Face Transformers

## Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

The trained BERT weights are stored with Git LFS. Install Git LFS before cloning
and run `git lfs pull` after cloning so the model weights are downloaded.

## Train TF-IDF Models

```powershell
python model_train.py
```

This saves:

- `hate_model.pkl`
- `vectorizer.pkl`

## Train BERT Model

For full training:

```powershell
python bert_train.py --epochs 3 --batch-size 16 --output-dir bert_hate_model
```

For a quick test run:

```powershell
python bert_train.py --sample-size 500 --epochs 1 --batch-size 8 --output-dir bert_hate_model_test
```

The Flask app automatically uses BERT when a trained model exists in `bert_hate_model/`.
If that folder is not present, it falls back to the existing TF-IDF model.

## Run The Web App

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000
```
