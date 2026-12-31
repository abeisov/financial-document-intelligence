# Financial Document Intelligence

> [English version](README.md)

Инструмент для анализа финансовых документов с проверяемыми ответами (web-приложение на FastAPI + CLI-конвейер): RAGFlow отвечает за хранение, индексацию и первичный поиск, внешний Reranker уточняет релевантность, Qwen формирует структурированный ответ, а сервер проверяет ссылки на фрагменты, цитаты и числа.

## Для кого и зачем нужен проект

Проект помогает финансовым аналитикам, аудиторам, кредитным специалистам и разработчикам задавать вопросы по финансовой отчётности, договорам и таблицам, не полагаясь на непроверенные пересказы LLM. Каждый ответ разделяет наблюдаемые факты из документа и интерпретацию, прикладывает ID фрагментов и номера страниц, сверяет цитаты с исходным текстом, проверяет все упомянутые числа по контексту и возвращает `insufficient_evidence`, если данных не хватает.

Проект поддерживает Anuar Beisov (`@abeisov`, Primary maintainer). В планах развития — проверка OCR для сканов, кроссплатформенный генератор тестовых PDF и многоязычная поддержка интерфейса и промптов.

## Стек и архитектура

Зависимости указаны в [`requirements.txt`](requirements.txt): FastAPI, Uvicorn, Pydantic v2, `requests`, `python-dotenv`, `pypdf`, `reportlab`, `python-multipart`, `pytest`, `httpx`; фронтенд (`web/static/`) написан на чистых HTML/CSS/JS без сборщика.

- **Web-MVP (`src/web.py`, `src/ragflow_client.py`, `src/web_analysis.py`, `src/security.py`, `api/index.py`)**:
  - выбор или создание Dataset в RAGFlow (`/api/datasets`);
  - загрузка одного файла за раз (`.pdf`, `.doc`, `.docx`, `.txt`, `.md`, `.csv`, `.xls`, `.xlsx`, `.ppt`, `.pptx`, `.png`, `.jpg`, `.jpeg`; лимит `MAX_UPLOAD_MB`, по умолчанию `4` МБ) и опрос статуса индексации (`/api/documents`);
  - гибридный поиск в RAGFlow (до 12 фрагментов) -> внешний Reranker (топ-5) -> Qwen в строгом JSON -> серверная проверка `source_id`, цитат и чисел (`/api/ask`);
  - опциональная HTTP Basic-аутентификация через `APP_PASSWORD` (`/api/health` остаётся открытым) и поддержка деплоя на Vercel (`api/index.py`, `vercel.json`).
- **CLI-конвейер (`src/cli.py`, `src/pipeline.py`, `src/extract.py`, `src/chunking.py`, `src/retrieval.py`, `src/answering.py`)**:
  - 9-этапная контрольная проверка (`preflight`, `extraction`, `chunking`, `embedding_search`, `reranking`, `qwen_answers`, `citations`, `no_outside_knowledge`, `artifact_safety`) с сохранением обезличенных отчётов в `artifacts/analysis.json` и `artifacts/test_report.json`.

## Быстрый старт

```bash
git clone https://github.com/abeisov/financial-document-intelligence.git
cd financial-document-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Заполните `.env` своими ключами и URL (`QWEN_*`, `EMBEDDER_*`, `RERANKER_*`, `RAGFLOW_URL`, `RAGFLOW_API_KEY`; при необходимости `APP_USER`, `APP_PASSWORD`, `MAX_UPLOAD_MB`). Не добавляйте `.env` и реальные документы в Git. В кабинете RAGFlow должна быть выбрана модель эмбеддингов по умолчанию.

Запуск web-интерфейса:

```bash
uvicorn src.web:app --reload            # http://127.0.0.1:8000 (API: /api/docs)
```

Запуск CLI-проверки и тестов:

```bash
python scripts/make_test_pdf.py         # создаёт фикстуру и data/ground_truth.json (сейчас использует шрифты macOS)
python -m src.cli                       # 9-этапный прогон, коды возврата: 0 PASS / 1 FAIL / 2 нет файла
pytest                                  # оффлайн-тесты
RUN_LIVE=1 pytest                       # плюс интеграционные live-тесты
```

## Ограничения текущей версии

- Интерфейс и системные промпты сейчас на русском языке; модель отвечает по-русски.
- Переменные `OCR_*` в `.env.example` зарезервированы под будущую OCR-проверку и пока не используются в `src/`.
- Система не даёт инвестиционных и кредитных рекомендаций.

## Сообщения об ошибках и участие

- Сообщайте об ошибках через [GitHub Issues](https://github.com/abeisov/financial-document-intelligence/issues) с указанием ОС, версии Python, режима (`web`/`cli`) и шагов воспроизведения — без API-ключей, заголовков `Authorization` и конфиденциальных документов.
- Для Pull Request создайте ветку от `main`, прогоните `pytest` и сохраняйте проверки обоснованности ответов (цитаты, страницы, числа).

## Лицензия

MIT License — см. файл [`LICENSE`](LICENSE).
