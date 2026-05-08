# User Guide

This guide covers two ways to run Geo-Mirror:

- With Docker
- Without Docker (backend + frontend in separate terminals)

## 1. Setup With Docker

### Prerequisites

- Docker Desktop installed and running

### Steps

1. From the project root, create your env file (if not already done):

```bash
cp .env.example .env
```

2. Edit `.env` and set:

```env
GOOGLE_MAPS_API_KEY=your_google_maps_api_key
```

3. Build and start services:

```bash
docker compose up --build
```

4. Open:

- Frontend: `https://localhost:3000`
- Backend docs: `http://localhost:8000/docs`

### Notes

- If `3000` is already in use on your machine:

```bash
FRONTEND_PORT=3001 docker compose up --build
```

Then open `https://localhost:3001`.

- If browser shows certificate warning on first open, that is expected for self-signed local certs.

## 2. Setup Without Docker

### Prerequisites

- Python 3.12+
- `uv` installed
- Node.js + npm installed

### Install Dependencies and Env Files

From the project root:

1. Backend env file:

```bash
cp .env.example .env
```

2. Frontend env file:

```bash
cp frontend/.env.example frontend/.env
```

Then edit `frontend/.env` and set:

```env
REACT_APP_GOOGLE_MAPS_API_KEY=your_google_maps_api_key
```

3. Backend dependencies:

```bash
uv sync
```

4. Frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

### Start Services in Two Terminals

Terminal 1 (Backend):

```bash
cd backend/apps
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2 (Frontend):

```bash
cd frontend
npm start
```

### Open App

- Frontend: `http://localhost:3000`
- Backend docs: `http://localhost:8000/docs`

The frontend dev server proxies `/api` calls to `http://localhost:8000`.
