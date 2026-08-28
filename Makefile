.PHONY: install download train demo test app lint

PYTHON ?= python
PIP ?= pip

install:
	$(PIP) install -e ".[dev]"

download:
	$(PYTHON) scripts/download_data.py

train:
	MPLBACKEND=Agg $(PYTHON) -m src.train

demo:
	$(PYTHON) scripts/demo_predict.py

test:
	$(PYTHON) -m pytest -q

app:
	$(PYTHON) -m streamlit run app.py

lint:
	$(PYTHON) -m ruff check src tests

all: install download train demo test
