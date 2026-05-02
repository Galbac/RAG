# RAG LangChain

FastAPI service that answers questions using `Ispolzovanie_metoda.pdf` as the source document.

## Run

```bash
cp .env.example .env
# set OPENAI_CHAT_API_KEY for OpenRouter
poetry install
poetry run uvicorn main:app --reload
```

The default embedding model is also routed through OpenRouter:
`nvidia/llama-nemotron-embed-vl-1b-v2:free`.

## Ask

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"О чем говорится в документе?"}'
```
