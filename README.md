# geo-mirror

## Local Setup (No Docker)

1. Configure environment variables:

	cp .env.example .env
	cp frontend/.env.example frontend/.env

2. Set API keys:

In `.env`:

	GOOGLE_MAPS_API_KEY=...your Google Maps API key...

In `frontend/.env`:

	REACT_APP_GOOGLE_MAPS_API_KEY=...your Google Maps API key...

3. Sync backend dependencies and create the virtual environment:

	uv sync

4. Install frontend dependencies:

	cd frontend && npm install && cd ..

5. Start backend (Terminal 1):

	cd backend/apps
	uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000

6. Start frontend (Terminal 2):

	cd frontend
	npm start

7. Open:

	http://localhost:3000  (frontend)

	http://localhost:8000/docs  (backend FastAPI docs)

Optional notebook kernel setup:

	uv run python -m ipykernel install --user --name geo-mirror --display-name "geo-mirror (uv)"

## Docker Setup

1. Configure `.env`:

	cp .env.example .env
	# then set GOOGLE_MAPS_API_KEY in .env

2. Build and start both services:

	docker compose up --build

3. Open:

	https://localhost:3000  (frontend via HTTPS)

	http://localhost:8000/docs  (backend FastAPI docs)

Notes:
- Frontend requests now use `/api/*` and are proxied by Nginx to the backend container.
- The HTTPS cert is self-signed for local development, so your browser will show a warning until trusted.
- If host port `3000` is already occupied, run with another host port:

	FRONTEND_PORT=3001 docker compose up --build

### Trusted Local HTTPS (No Browser Warning)

If you want browser-trusted local HTTPS for `localhost`, use `mkcert`:

1. Install and initialize mkcert (macOS):

	brew install mkcert
	mkcert -install

2. Generate localhost cert files used by Docker:

	mkdir -p frontend/certs
	mkcert -cert-file frontend/certs/localhost.crt -key-file frontend/certs/localhost.key localhost 127.0.0.1 ::1

3. Rebuild/restart frontend:

	docker compose up --build -d frontend

The frontend container loads certs from `frontend/certs`. If none are present, it falls back to self-signed cert generation.
