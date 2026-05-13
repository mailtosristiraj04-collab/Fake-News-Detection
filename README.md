# Fake News Detection using Deep Learning (BERT NLP Model)

A production-style university project for classifying news articles as `FAKE` or `REAL` using a Transformer-based Deep Learning model.

This repository combines:

- a `FastAPI` backend for inference and model metadata
- a `React + Vite + Tailwind CSS` frontend for interactive prediction
- a `PyTorch + Hugging Face Transformers` training pipeline using `bert-base-uncased`
- baseline `Logistic Regression` and `MLP` models for comparison

## Project Highlights

- Deep Learning model built with `BERT (bert-base-uncased)`
- Binary classification:
  - `FAKE -> 0`
  - `REAL -> 1`
- End-to-end pipeline:
  - dataset loading
  - tokenization
  - training
  - inference API
  - frontend UI
- Model comparison across:
  - Logistic Regression
  - MLP
  - BERT
- Confidence score output in API and UI
- URL-based article extraction support
- Good structure for viva, resume, and demo presentation

## Screenshots

### Homepage

![Homepage](./docs/images/homepage-preview.svg)

### Prediction Result

![Prediction Result](./docs/images/prediction-result.svg)

### Loading Animation

![Loading State](./docs/images/loading-state.svg)

### Confidence Score

![Confidence Score](./docs/images/confidence-score.svg)

## Architecture Diagram

```mermaid
flowchart LR
    A["User"] --> B["React Frontend (Vite + Tailwind)"]
    B --> C["FastAPI Backend"]
    C --> D["Input Validation (Pydantic Schemas)"]
    D --> E["Text Preparation"]
    E --> F["BERT Tokenizer"]
    F --> G["BERT Classifier (PyTorch + Transformers)"]
    G --> H["Post-processing + Confidence Score"]
    H --> I["Prediction Response (FAKE / REAL)"]
    C --> J["Model Metadata"]
    J --> K["Metrics + Comparison"]

    L["Training Script"] --> M["CSV Dataset"]
    M --> N["Train / Test Split"]
    N --> O["BERT Fine-tuning"]
    N --> P["Baseline ML Models"]
    O --> Q["Saved Model Artifacts"]
    P --> R["Comparison Metrics"]
    Q --> C
    R --> J
```

## Folder Structure

```text
project/
├── backend/
│   ├── artifacts/
│   ├── data/
│   ├── model/
│   │   └── bert_model.py
│   ├── utils/
│   ├── main.py
│   ├── schemas.py
│   ├── train.py
│   └── requirements.txt
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── services/
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Tech Stack

### Backend

- `FastAPI`
- `PyTorch`
- `Transformers`
- `Uvicorn`
- `scikit-learn`
- `pandas`

### Frontend

- `React`
- `Vite`
- `Tailwind CSS`
- `Axios`
- `Framer Motion`

## Deep Learning Model Details

This project is not just a traditional machine learning classifier. The primary model is a fine-tuned Transformer:

- Base model: `bert-base-uncased`
- Library: `Hugging Face Transformers`
- Framework: `PyTorch`
- Task: binary sequence classification
- Output labels:
  - `0 = FAKE`
  - `1 = REAL`

### Tokenizer

The backend uses `BertTokenizer` to convert input text into token IDs and attention masks.

### Classification Model

The main model is `BertForSequenceClassification` with:

- `num_labels = 2`
- softmax-based probability output
- threshold-aware prediction logic

### Dataset Class

Training uses a custom PyTorch dataset in [backend/model/bert_model.py](./backend/model/bert_model.py) through `torch.utils.data.Dataset`.

### Training Loop

The BERT training pipeline includes:

- forward pass
- loss calculation
- backpropagation
- optimizer step using `AdamW`
- evaluation on a held-out test set

## Model Training Configuration

The current trained run metadata reports:

- Hugging Face model: `bert-base-uncased`
- Dataset used: `Fake.csv + True.csv (sampled 12000 rows)`
- Epochs: `1`
- Batch size: `8`
- Learning rate: `2e-5`
- Max sequence length: `192`
- Device used during saved run: `cpu`

## Model Performance

### BERT

- Accuracy: `99.92%`
- Precision: `100.00%`
- Recall: `99.82%`
- F1-score: `99.91%`

Confusion matrix:

```text
[[1261, 0],
 [   2, 1137]]
```

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| BERT | 99.92% | 100.00% | 99.82% | 99.91% |
| MLP | 98.17% | 97.73% | 98.42% | 98.08% |
| Logistic Regression | 97.88% | 97.39% | 98.16% | 97.77% |

### Important Note About These Numbers

These metrics come from the available dataset split and are useful for model comparison inside the project. They do **not** mean the system is a perfect real-world fact checker. Real articles from unseen domains can still be challenging.

## How the System Works

1. The user enters a headline, article text, or URL.
2. The frontend sends the request to the FastAPI backend.
3. The backend cleans and combines the input text.
4. The text is tokenized using `BertTokenizer`.
5. `BertForSequenceClassification` predicts `FAKE` or `REAL`.
6. The backend computes confidence and returns JSON.
7. The frontend renders the result with a visual confidence indicator.

## API Endpoints

### `GET /health`

Checks whether the API is running and whether a trained model is available.

Example response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `GET /model-info`

Returns metadata about the current model, metrics, dataset, and comparison values.

Example response:

```json
{
  "model_name": "bert-base-uncased",
  "architecture": "Transformer-based Deep Learning (BERT)",
  "dataset_used": "Fake.csv + True.csv (sampled 12000 rows)",
  "metrics": {
    "accuracy": 0.9991666666666666,
    "precision": 1.0,
    "recall": 0.9982440737489026,
    "f1_score": 0.9991212653778558,
    "confusion_matrix": [[1261, 0], [2, 1137]],
    "real_threshold": 0.35
  }
}
```

### `POST /predict`

Send article text for single prediction.

Request:

```json
{
  "headline": "University team publishes new climate adaptation report",
  "text": "A university research group published a data-backed climate report with adaptation guidance for flood-prone regions and local planning offices."
}
```

Response:

```json
{
  "prediction": "REAL",
  "confidence": 0.91,
  "probabilities": {
    "FAKE": 0.09,
    "REAL": 0.91
  },
  "processed_text": "university team publishes new climate adaptation report a university research group published a data-backed climate report with adaptation guidance for flood-prone regions and local planning offices."
}
```

### `POST /predict/batch`

Send multiple items in one request.

Request:

```json
{
  "items": [
    {
      "headline": "City introduces electric buses to reduce air pollution",
      "text": "The city transport department announced the launch of electric buses as part of a public clean mobility initiative."
    },
    {
      "headline": "Celebrity controls weather with hidden machine",
      "text": "A viral post claims a celebrity has a secret machine used to control storms around the world, but it provides no verified evidence."
    }
  ]
}
```

### `POST /predict/url`

Extracts article text from a URL and classifies it.

Request:

```json
{
  "url": "https://example.com/news-article"
}
```

## Run Locally

### Backend

Recommended Python version: `3.11` or `3.12`

```bash
cd backend
pip install -r requirements.txt
python train.py --data data/news_sample.csv
uvicorn main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open:

`http://localhost:5173`

## Important: Trained Model Is Not Included In GitHub

The trained model folder is excluded from GitHub because model weights are large and would unnecessarily increase repository size.

Ignored folder:

```text
backend/artifacts/bert_fake_news/
```

If someone clones this repository, they should train the model locally before expecting predictions to work.

Run:

```bash
cd backend
python train.py --data data/news_sample.csv
```

For a better model, train with a larger dataset:

```bash
python train.py --data data
```

After training, start the backend:

```bash
uvicorn main:app --reload
```

## Environment Variables

### Backend

Create `backend/.env` from `backend/.env.example` if needed.

### Frontend

Create `frontend/.env` and set:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

## Why BERT Instead of Only Traditional ML?

Traditional ML models such as Logistic Regression and MLP depend on manually engineered vector features like TF-IDF.

BERT improves the project because it:

- understands context better than bag-of-words methods
- captures richer semantic meaning
- handles word relationships more effectively
- gives a strong Deep Learning component for academic evaluation

This helps the project clearly demonstrate the difference between:

- classical machine learning
- modern Transformer-based deep learning

## Limitations

- The system is a text classifier, not a live internet fact-checking engine.
- Real-world news from new domains may still be misclassified.
- Confidence is model confidence, not guaranteed truth.
- Very short headlines without article context can be harder to classify reliably.

## Deployment

### Should You Deploy It?

Yes, if you want to use it for:

- resume projects
- viva demo
- external portfolio
- showing a working full-stack Deep Learning application

If this is only for offline evaluation, deployment is optional.

### Recommended Deployment Setup

- Frontend: `Vercel`
- Backend: `Render`

This split is simple, common, and friendly for student projects.

### Frontend Deployment on Vercel

According to Vercel's Vite deployment docs, you can deploy a Vite app by importing the repo or running the `vercel` CLI from the project root of the frontend app. You can also deploy through Git integration. Sources: [Vite on Vercel](https://vercel.com/docs/frameworks/frontend/vite), [Deploying to Vercel](https://vercel.com/docs/deployments/deployment-methods).

Steps:

1. Push this repository to GitHub.
2. Go to Vercel and create a new project.
3. Import the repository.
4. Set the root directory to `frontend`.
5. Add environment variable:
   - `VITE_API_BASE_URL=<your-backend-url>`
6. Deploy.

### Backend Deployment on Render

Render's FastAPI docs describe the standard setup as:

- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Source: [Render FastAPI Deployment Guide](https://render.com/docs/deploy-fastapi)

Steps:

1. Go to Render and create a new Web Service.
2. Connect your GitHub repository.
3. Set the root directory to `backend`.
4. Use:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add any required environment variables.
6. Deploy.

### After Deployment

Update the frontend environment variable:

```env
VITE_API_BASE_URL=https://your-render-service.onrender.com
```

Then redeploy the frontend.

## Viva Questions You Can Answer

- Why did you choose BERT for fake news detection?
- What is the difference between tokenization and vectorization?
- Why is BERT considered a Deep Learning model?
- What is the role of `attention_mask`?
- Why do we use `AdamW`?
- What is the meaning of precision, recall, and F1-score?
- Why compare BERT with Logistic Regression and MLP?
- Why are trained weights excluded from GitHub?

## Future Improvements

- use a larger and more diverse dataset
- add source credibility features
- support multilingual classification
- add model explainability such as attention visualization
- deploy with persistent model storage and caching

## License

This project is intended for academic and educational use.
