# ANC Information Assistant

A lightweight conversational agent providing evidence-based antenatal care (ANC) information, grounded in WHO ANC Guidelines (2016). Built for the Gates Foundation AI Fellows Technical Assessment.

## Setup

### 1. Create a virtual environment
```bash
cd ~/Documents/ANCAgent
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API keys
Edit `.env` and replace the placeholder values:
```
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
```

### 4. Run the app
```bash
streamlit run app.py
```

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| UI | [Streamlit](https://streamlit.io) | Conversational web interface |
| Generation | Claude Sonnet 4.6 (`claude-sonnet-4-6`) | Evidence-based response generation |
| Classification | Claude Haiku 4.5 (`claude-haiku-4-5-20251001`) | Intent classification + constitutional validation |
| Embeddings | OpenAI `text-embedding-3-large` | WHO guideline passage embeddings (run once at startup) |
| Vector store | [ChromaDB](https://www.trychroma.com) (in-memory) | Retrieval-augmented generation over WHO guidelines |
| Knowledge base | WHO ANC Guidelines (2016) | 40+ structured passages covering antenatal care |

## Project Structure

```
ANCAgent/
├── app.py                    # Streamlit UI
├── agent.py                  # Orchestration + constitutional validator
├── guardrails.py             # Pre-LLM safety classification (2 layers)
├── knowledge_base.py         # WHO guideline RAG (ChromaDB + OpenAI embeddings)
├── knowledge/
│   └── who_anc_guidelines.json  # 40+ structured WHO ANC passages
├── evaluation/
│   ├── test_cases.py         # 35 test cases across 9 categories
│   ├── rubric.py             # 4-dimension weighted scoring rubric
│   └── run_eval.py           # Evaluation runner + benchmark notes
├── logs/                     # Safety incident logs (gitignored)
├── .env                      # API keys (gitignored)
└── requirements.txt
```

## What Was Deliberately Excluded

| Feature | Reason |
|---|---|
| Persistent database | Privacy-by-design — no health data stored beyond session |
| Cloud vector DB | Local Chroma runs offline — appropriate for LMIC deployment contexts |
| Voice interface | Noted as critical production feature; excluded to avoid fragile browser audio |
| Multi-language | Noted in memo as production requirement; Claude handles it natively |
| User accounts | No PII collection |
