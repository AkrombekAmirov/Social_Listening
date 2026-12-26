# Social Listening & Sentiment Analysis

O'zbekiston Respublikasi Ta'lim va ilm-fan vazirligi uchun ijtimoiy tarmoqlardagi (**YouTube**, **Telegram**, **Yangiliklar saytlari**) ta'limga oid izohlarni yig'ib, lokal AI (**Ollama**) orqali tahlil qiladigan va rahbariyatga qulay veb-panelda taqdim etadigan platforma.

## Arxitektura

- `config.py` — `.env` orqali barcha API kalitlar va sozlamalar (`.env.example` asosida).
- `database.py` — `SQLite` (`social_listening.db`) bazasi (`sources`, `contents`, `comments` jadvallari).
- `collectors/` — `youtube_collector.py` (YouTube Data API v3), `telegram_collector.py` (Telethon), `news_collector.py` (RSS + BeautifulSoup), `seed_demo.py` (demo ma'lumotlar).
- `analyzer/ollama_client.py` — 4 GB VRAM (RTX 3050 Ti) uchun optimallashtirilgan lokal Ollama tahlilchisi (`qwen2.5:3b`) va oflayn zaxira (fallback) rejimi.
- `api/main.py` — FastAPI backend (`GET /api/stats`, `GET /api/comments`, `POST /api/scan`, `GET /api/health`).
- `web/index.html` — Tailwind CSS + Chart.js + Vanilla JS rahbariyat dashboardi va **Modal Video Preview**.

## Ishga tushirish

1. `.env.example` faylidan `.env` nusxa oling va kalitlarni kiriting.
2. Lokal AI (Ollama) ni o'rnatib, 4 GB VRAM ga mos modelni yuklang:
   ```powershell
   winget install Ollama.Ollama
   ollama pull qwen2.5:3b
   ```
3. Demo ma'lumotlarni bazaga yozish va AI tahlilni ishga tushirish:
   ```powershell
   D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m collectors.seed_demo
   D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m analyzer.ollama_client
   ```
4. FastAPI serverni ishga tushirish:
   ```powershell
   D:\ASOSIYMALUMOTLAR\PyCharmProject\Aiogram3\venv\Scripts\python.exe -m uvicorn api.main:app --reload
   ```
   Brauzerda oching: `http://127.0.0.1:8000`
