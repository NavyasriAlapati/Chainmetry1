.PHONY: test verify dashboard api rebuild

test:
	python -m pytest -q
verify:
	PYTHONPATH=src python -m chainmetry.verify
dashboard:
	python -m streamlit run dashboard/app.py
api:
	python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
rebuild:
	PYTHONPATH=src python -m chainmetry.finalize
