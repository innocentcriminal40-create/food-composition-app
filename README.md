# 🥘 Pakistan Food Composition AI

An AI chatbot that answers questions about the nutritional composition of Pakistani foods, using the
**Food Composition Table for Pakistan** (FAO) as its only source of nutritional numbers. Every
answer shows PDF page references, and the bot is instructed to say "not found" instead of guessing.

---

## 1. Project overview

You ask a question such as *"Compare the protein in rice and wheat"*. The app:

1. finds the most relevant rows and passages of the FAO document (semantic search with FAISS plus food-name matching),
2. sends **only those excerpts** to a Groq language model with strict anti-hallucination rules,
3. shows the answer with `Source: Food Composition Table for Pakistan, Page XX.` and an expandable list of the excerpts used.

> ⚠️ **Important discovery about the PDF:** the FAO file appears to be a **scanned image of the printed 2001 book**
> (it has no machine-readable text layer). The app therefore includes **OCR** (text recognition from images).
> OCR is slow, so you run it **once on your own computer** (Part C below) and upload the result.
> If the PDF turns out to contain real text, the app builds everything by itself on first start and you can skip Part C.

## 2. Features

- Chat interface, suggested questions, loading indicator, clear-chat button, session history and follow-up questions
- Comparison tables for multi-food questions
- Page citations and expandable source excerpts
- Table rows turned into structured records (food name + code + group + every nutrient with its column heading), so numbers never get separated from their labels
- Relevance threshold: irrelevant questions get "not found" instead of an invented answer
- Safety net: numbers with units in an answer that are *not* found in the retrieved excerpts are flagged for you
- Friendly handling of Groq rate limits (429), connection errors, wrong/retired model names and missing keys
- PDF is downloaded once and cached; the index is reused unless the PDF, pipeline or model changes
- Sidebar: status, page/chunk counts, models in use, **Rebuild knowledge base**, **Clear conversation**

## 3. Technologies used

| Purpose | Tool |
|---|---|
| Language / UI | Python 3.12, Streamlit |
| LLM | Groq API (default model `openai/gpt-oss-120b`, configurable) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, run through **fastembed** (ONNX) |
| Vector database | FAISS (CPU) |
| PDF reading | PyMuPDF (+ RapidOCR for scanned pages, used locally) |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` (`langchain-text-splitters`) |
| Config | python-dotenv |

*Why fastembed?* It uses the exact same MiniLM model but needs far less memory than PyTorch, which matters on
Render's free 512 MB instances.

## 4. Folder structure

```
your-project/
├── app.py              # the whole application
├── requirements.txt    # dependencies
├── README.md           # this file
├── .env                # LOCAL ONLY: your secret key (never upload this)
├── data/               # created automatically
│   ├── faiss.index     # search index           (upload to GitHub for Render)
│   ├── chunks.json     # text + metadata       (upload to GitHub for Render)
│   ├── manifest.json   # version info          (upload to GitHub for Render)
│   ├── ocr_cache.json  # saved OCR results     (optional, speeds up rebuilds)
│   └── food_composition_table_pakistan.pdf   # downloaded PDF (no need to upload)
└── .model_cache/       # embedding model download (never upload)
```

## 5. Get a free Groq API key

1. Go to <https://console.groq.com> and sign up (free).
2. Open **API Keys** → **Create API Key** → copy the key (it starts with `gsk_`).
3. Keep it secret. Do not paste it into `app.py` or upload it to GitHub.

Groq changes its model list from time to time. `llama-3.3-70b-versatile` was **retired for free accounts on 16 Aug 2026**,
so this app defaults to `openai/gpt-oss-120b`. Current models are listed at <https://console.groq.com/docs/models>;
switch by changing only the `GROQ_MODEL` setting.

## 6. Run locally

Install **Python 3.12** from python.org, then open a terminal in the project folder.

**Windows**
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
**Mac / Linux**
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a file named **`.env`** in the same folder (plain text):
```
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### Part C – Build the knowledge base once (needed if the PDF is a scan)

```
pip install rapidocr-onnxruntime
python app.py --build
```
This downloads the PDF, reads every page with OCR (roughly 2–5 seconds per page, so expect several minutes),
creates the embeddings and writes the `data/` folder. It prints progress as it runs. Interrupted? Run it again; finished pages are remembered.

Then start the app:
```
streamlit run app.py
```
Open the address shown (usually <http://localhost:8501>). The first question downloads the ~90 MB embedding model once.

> If you skip `python app.py --build`, the app tries to build on first start. That works for text PDFs; for a scanned PDF it
> shows a message telling you to follow this step.

## 7. Environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `GROQ_API_KEY` | **yes** | – | Your Groq key |
| `GROQ_MODEL` | no | `openai/gpt-oss-120b` | Groq model name |
| `TOP_K` | no | `8` | Excerpts sent to the model (more for comparisons/lists) |
| `MIN_SCORE` | no | `0.25` | Relevance threshold (0–1). Raise it for stricter answers, lower it if good questions return "not found" |
| `MAX_CONTEXT_CHARS` | no | `7000` | Size of context sent to Groq (keeps you inside free-tier token limits) |
| `OCR_DPI` | no | `200` | OCR image resolution; try `300` if numbers are misread (rebuild afterwards) |
| `OCR_ENABLED` | no | `1` | Set `0` to disable OCR entirely |
| `PDF_URL`, `DATA_DIR`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | no | see `app.py` | Advanced |

## 8. Deploy on Render

**Step 1 – Put the project on GitHub** (a *private* repository is recommended).
Upload with the GitHub web page (**Add file → Upload files**): `app.py`, `requirements.txt`, `README.md` and the three files
`data/faiss.index`, `data/chunks.json`, `data/manifest.json` (keep the `data` folder name; `data/ocr_cache.json` is optional).
**Do not upload `.env`, `venv/` or `.model_cache/`.** You do not need to upload the PDF.

**Step 2 – Create the service.** On <https://render.com>: **New + → Web Service** → connect your GitHub repo, then set:

| Setting | Value |
|---|---|
| Language / Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` |
| Instance Type | Free |

**Step 3 – Environment variables** (Render → your service → **Environment**):

| Key | Value |
|---|---|
| `GROQ_API_KEY` | your `gsk_...` key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `PYTHON_VERSION` | `3.12.3` |

**Step 4 – Deploy.** Click **Create Web Service** and wait for the build. Open the `onrender.com` link.

### Free-tier limitations you should know

- **Ephemeral disk:** files created while the app runs (downloaded PDF, model cache, rebuilt index) vanish on every redeploy/restart.
  That is why the prebuilt `data/` files are stored in GitHub: they come back with every deploy.
- **Sleeping:** free services sleep after ~15 minutes without visitors. The first visit afterwards takes about a minute, and the first
  question re-downloads the ~90 MB embedding model.
- **Memory (512 MB):** the app is designed to fit, but if Render reports "out of memory", upgrade the instance or lower `TOP_K`.
- **Rebuild button on Render:** fine for text PDFs; for a scanned PDF rebuild locally (OCR is not installed on Render) and re-upload the `data` files. If a rebuild fails, the app keeps using the old index.
- If you update `app.py` in a way that changes ingestion, the `PIPELINE_VERSION` number in it changes and you must rebuild locally and re-upload `data/`.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| "The Groq API key is missing / rejected" | Check `GROQ_API_KEY` in `.env` (local) or Render → Environment. Restart/redeploy after changing. |
| "Model … is not available / retired" | Pick a current model at <https://console.groq.com/docs/models> and set `GROQ_MODEL`. |
| "Rate limit reached" | Free-tier limit. Wait a minute and retry; ask fewer questions per minute; or try a smaller model such as `openai/gpt-oss-20b`. |
| "Could not download the FAO PDF" | Check internet/FAO website. Or download the PDF manually, save it as `data/food_composition_table_pakistan.pdf`, then rebuild. |
| "This PDF is a scanned image … OCR" | Follow Part C: `pip install rapidocr-onnxruntime`, then `python app.py --build`. |
| Sidebar says no structured table rows detected | OCR/table layout could not be aligned. Answers use page text only (less precise). Try `OCR_DPI=300`, delete `data/ocr_cache.json`, rebuild. |
| A number looks wrong | The PDF is scanned, so OCR can misread digits. Always check the cited page (PDF page numbers can differ from printed page numbers). |
| "Not found" for a food that exists | Use the name as printed in the table (e.g. "chickpea", "milk, buffalo"); lower `MIN_SCORE` to `0.2`. |
| Embedding model could not be loaded | The server needs internet on first use to download it (~90 MB). Retry; check Render logs. |
| Build fails on Render | Make sure `PYTHON_VERSION` is `3.12.3` and that `requirements.txt` was uploaded unchanged. |
| App does not open on Render | Start Command must be exactly `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`. |

## 10. Known limitations (please read)

- Answers are only as good as the retrieved excerpts. Questions like *"which foods are rich in fibre?"* are answered from the foods
  retrieved, **not** a full ranking of the whole table; the bot says so.
- Wide printed tables may continue on a facing page. A food's row only contains the nutrient columns printed on the same page.
- Values are per 100 g only when the page says so; otherwise the bot tells you the basis is not stated.
- This is information from a reference table, **not medical or dietary advice**.

## 11. Testing status

Verified in my test environment: Python syntax; clean install of `requirements.txt` with no dependency conflicts; PDF text extraction;
table-to-record parsing (including continuation pages without headers); OCR of a scanned test PDF; FAISS build, save and reload;
hybrid retrieval and relevance threshold; "not found" behaviour; page citations; number cross-check; Groq error handling (missing key,
rate limit, connection failure); the Streamlit chat flow; and the start command.

**Not testable in my environment (no access to these services), so please check them on your first run:** the live download from fao.org,
the real PDF's table layout and OCR accuracy (I tested a synthetic FAO-style table), the real embedding-model download, and a real Groq
answer with your key. After building, open the sidebar and confirm "Parsed food-table rows" is greater than zero, then spot-check a few
foods against the cited pages.
