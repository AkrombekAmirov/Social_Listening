# Social Listening & Sentiment Analysis

O'zbekiston Respublikasi Ta'lim va ilm-fan vazirligi uchun ijtimoiy tarmoqlardagi (**YouTube**, **Telegram**, **Yangiliklar saytlari**) ta'limga oid izohlarni yig'ib, lokal AI (**Ollama `qwen2.5:3b`**, 4 GB VRAM GPU-first) orqali tahlil qiladigan va rahbariyatga qulay veb-panelda taqdim etadigan **Google Gen-AI (`paths/1282`)** standartidagi platforma.

## Arxitektura

- `config.py` — `.env` sozlamalari, 4 GB VRAM profillari (`balanced` 2048/256, `max_vram` 4096/512, `safe_min` 1024/128) va `PROMPT_VERSION=sentiment_v2`.
- `database.py` — `SQLite` (`social_listening.db`) bazasi (`sources`, `contents`, `comments` + xavfsiz `ALTER TABLE` migratsiyasi).
- `collectors/` — `youtube_collector.py`, `telegram_collector.py`, `news_collector.py`, `seed_demo.py`.
- `analyzer/` — `schemas.py` (Pydantic v2 strict structured outputs), `prompts/sentiment_v1.txt` & `sentiment_v2.txt` (versiyalangan modular promptlar), `ollama_client.py` (GPU-first auto-tuning, cold-start 120s timeout, retry/backoff + fallback, `--reanalyze` CLI).
- `evals/` — `golden_dataset.json` (12 ta realistik izoh) va `run_eval.py` (`--prompt-version`, `--vram-profile`, `FAIL` diagnostikasi va VRAM Guard).
- `utils/logger.py` — `logs/app.log` ga strukturaviy JSON-line observability loglari.
- `api/main.py` & `web/index.html` — FastAPI backend va Grounding UI (`evidence_quote`, `confidence`, `model/prompt_version`, `latency_ms`) hamda Modal Video Preview.

## Windows 4 GB VRAM (RTX 3050 Ti) uchun Ollama sozlamalari

Ollama serverini ishga tushirishdan oldin quyidagi Windows muhit o'zgaruvchilarini o'rnating (VRAM tejash va 100% GPU uchun):

```powershell
setx OLLAMA_MAX_LOADED_MODELS 1
setx OLLAMA_NUM_PARALLEL 1
setx OLLAMA_KEEP_ALIVE 15m
setx OLLAMA_FLASH_ATTENTION 1
setx OLLAMA_KV_CACHE_TYPE q8_0
```
*(O'zgaruvchilar kuchga kirishi uchun Ollama ilovasini qayta ishga tushiring.)*

## Ishga tushirish

```powershell
cd D:\ASOSIYMALUMOTLAR\PyCharmProject\Social_Listening

# 1. Modelni yuklab olish (1 marta)
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b

# 2. Prompt va VRAM profilini baholash (sentiment_v1 vs sentiment_v2, balanced vs max_vram)
D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m evals.run_eval --prompt-version sentiment_v2 --vram-profile balanced
D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m evals.run_eval --prompt-version sentiment_v2 --vram-profile max_vram

# 3. Bazadagi fallback yozuvlarni real qwen2.5:3b + sentiment_v2 bilan xavfsiz qayta tahlil qilish
D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m analyzer.ollama_client --reanalyze fallback --prompt-version sentiment_v2

# 4. FastAPI serverni ishga tushirish (http://127.0.0.1:8000)
D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m uvicorn api.main:app --reload
```
