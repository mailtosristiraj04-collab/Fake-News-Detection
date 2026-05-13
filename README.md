# Fake News Detection using BERT

A full-stack fake news detection project built with `FastAPI`, `React`, `PyTorch`, and `Hugging Face Transformers`.

The system classifies a news article as:

- `FAKE` -> `0`
- `REAL` -> `1`

It uses `bert-base-uncased` as the main Deep Learning model and also includes `Logistic Regression` and `MLP` baselines for comparison.

## Features

- BERT-based binary text classification
- FastAPI backend for inference
- React frontend for interactive testing
- confidence score in API and UI
- batch prediction support
- URL-based article analysis
- model comparison with classical ML baselines

## Tech Stack

### Backend

- FastAPI
- PyTorch
- Transformers
- Uvicorn
- scikit-learn
- pandas

### Frontend

- React
- Vite
- Tailwind CSS
- Axios
- Framer Motion

## Project Structure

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
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Architecture

```mermaid
flowchart LR
    A["User Input"] --> B["React Frontend"]
    B --> C["FastAPI API"]
    C --> D["Text Cleaning + Formatting"]
    D --> E["BERT Tokenizer"]
    E --> F["BERT Classifier"]
    F --> G["Prediction + Confidence"]
    G --> B

    H["CSV Dataset"] --> I["Training Pipeline"]
    I --> J["Saved Model"]
    J --> C
```

## Model Details

Main model:

- `bert-base-uncased`
- `BertTokenizer`
- `BertForSequenceClassification`
- `AdamW` optimizer
- PyTorch `Dataset` and `DataLoader`

Training includes:

- tokenization
- forward pass
- loss calculation
- backpropagation
- optimizer step
- evaluation with accuracy, precision, recall, and F1-score

## Model Performance

Current saved metrics from the trained run:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| BERT | 99.92% | 100.00% | 99.82% | 99.91% |
| MLP | 98.17% | 97.73% | 98.42% | 98.08% |
| Logistic Regression | 97.88% | 97.39% | 98.16% | 97.77% |

## API Endpoints

### `GET /health`

Checks whether the API is running and whether a trained model is available.

### `GET /model-info`

Returns model metadata, dataset information, metrics, and comparison results.

### `POST /predict`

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
  }
}
```

### `POST /predict/batch`

Predicts multiple inputs in one request.

### `POST /predict/url`

Extracts article text from a URL and predicts the result.

## Screenshots

Add real screenshots from your local app or deployed version to:

- `docs/screenshots/homepage.png`
- `docs/screenshots/prediction-result.png`
- `docs/screenshots/loading-state.png`
- `docs/screenshots/confidence-score.png`

Then update this section if needed:

### Homepage

![Homepage](./docs/screenshots/homepage.png)

### Prediction Result

![Prediction Result](./docs/screenshots/prediction-result.png)

### Loading State

![Loading State](./docs/screenshots/loading-state.png)

### Confidence Score

![Confidence Score](./docs/screenshots/confidence-score.png)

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

## Important Note About Model Files

The trained model is excluded from GitHub because of size limitations.

Ignored path:

```text
backend/artifacts/bert_fake_news/
```

If someone clones the project, they need to train the model first before using prediction.

Run:

```bash
cd backend
python train.py --data data/news_sample.csv
```

Then start the backend:

```bash
uvicorn main:app --reload
```

## Deployment

Yes, this project can be deployed.

Recommended setup:

- frontend on `Vercel`
- backend on `Render`

### Frontend on Vercel

1. Push the project to GitHub.
2. Import the repository into Vercel.
3. Set the root directory to `frontend`.
4. Add:

```env
VITE_API_BASE_URL=https://your-backend-url.onrender.com
```

5. Deploy.

Reference: [Vite on Vercel](https://vercel.com/docs/frameworks/frontend/vite)

### Backend on Render

1. Create a new Web Service in Render.
2. Connect the same GitHub repository.
3. Set the root directory to `backend`.
4. Use:

- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

5. Deploy.

Reference: [Deploy FastAPI on Render](https://render.com/docs/deploy-fastapi)
