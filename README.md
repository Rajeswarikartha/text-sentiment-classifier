# Text Sentiment Classifier

A REST API that predicts whether a product review is positive or negative.
Built with Scikit-learn and FastAPI.

## Setup

```bash
python3 -m venv ai_env
source ai_env/bin/activate
pip install -r requirements.txt
```

## Usage

Train the model:
```bash
python3 model.py
```

Start the API:
```bash
uvicorn main:app --reload
```

Send a request to `http://127.0.0.1:8000/predict` with:
```json
{
  "input": "Your review text here"
}
```