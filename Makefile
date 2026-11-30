# DeepFrame MEGA Makefile — Owner: Adarsh Kumar
.PHONY: install test train serve dashboard docker clean
install:
	pip install -r requirements.txt && pip install -e .
test:
	pytest tests/ -v
train:
	python scripts/train_classification.py --config configs/resnet50.yaml
serve:
	uvicorn api.main:app --reload --port 8000
dashboard:
	streamlit run frontend/dashboard.py
docker:
	docker compose up --build
clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null; echo cleaned
