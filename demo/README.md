# Lighthouse demo

The chatbot demo at <https://lighthouse.chat.library.sc.edu>, running on one
EC2 instance.

```mermaid
flowchart LR
    browser[Browser] -->|HTTPS| nginx
    subgraph ec2 [EC2 instance]
        nginx -->|location /| static["/var/www/html<br/>static frontend"]
        nginx -->|/api/*| backend["backend.service<br/>FastAPI · 127.0.0.1:3000"]
        backend -->|model=SC · REST webhook| rasa["safechat.service<br/>Rasa · 127.0.0.1:3001"]
        backend -->|POST /solve| sgc["sgc.service<br/>SafeGenChat · 127.0.0.1:8001"]
        sgc -->|S1: /generate RAG| backend
        sgc -->|S2: /generate SC| backend
        backend -->|BM25 search| pg17[("PostgreSQL 17 · :5433<br/>lighthouse_rag_pages")]
        pg16[("PostgreSQL 16 · :5432<br/>no connections")]
    end
    backend -->|InvokeModel| bedrock["AWS Bedrock<br/>M14 · Llama 3.1 8B"]
    sgc -.->|embedding model| hf[Hugging Face Hub]

    linkStyle 5,6 stroke:#0c8573
    style pg16 stroke-dasharray: 5 5
```

## Deploy

On the instance, from the repo root:

```bash
bash demo/deploy.sh
```

It pulls `main`, syncs the backend, runs the offline tests, restarts the
backend and SafeChat, deploys the frontend and runs smoke checks. Use
`--no-pull` to redeploy the current commit, or `--frontend-only` to only copy
the frontend. SGC is deployed from its own repo.

## Where things are

| Folder | What |
|---|---|
| [`backend/`](backend/README.md) | FastAPI API: chatbots, RAG, warm-up |
| [`frontend/`](frontend/) | Static site served by nginx |
| [`safechat/`](safechat/README.md) | Rasa chatbot (Python 3.8) |
