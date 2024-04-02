.PHONY: install fmt lint test train-champion train-challenger api dashboard up down

install:
	pip install -r requirements.txt

fmt:
	python -m black src tests

lint:
	python -m ruff check src tests

test:
	pytest -q

train-champion:
	python -m training.train_champion

train-challenger:
	python -m training.train_challenger

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port $${API_PORT:-8080}

dashboard:
	streamlit run dashboard/app.py --server.port $${DASHBOARD_PORT:-8501}

up:
	docker compose up -d --build

down:
	docker compose down -v
