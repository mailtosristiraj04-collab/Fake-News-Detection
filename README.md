# Fake News Detection using Deep Learning (BERT NLP Model)

Full-stack project with:

- `backend/`: FastAPI + PyTorch + Hugging Face Transformers
- `frontend/`: React + Vite + Tailwind CSS + Framer Motion

## Quick Start

Recommended backend Python version: `3.11` or `3.12`

This project uses PyTorch and Hugging Face Transformers. If your system Python is newer and package installation fails, create a virtual environment with Python 3.11/3.12 for the backend.

### Backend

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

Open `http://localhost:5173`.
