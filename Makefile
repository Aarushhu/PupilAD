PYTHON ?= .venv/bin/python
PUPILAD = PYTHONPATH=src $(PYTHON) -m pupilad

.PHONY: install download preprocess features pupil-features validate train tau-bridge lcei all test format

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

download:
	$(PUPILAD) download

preprocess:
	$(PUPILAD) preprocess

features:
	$(PUPILAD) features

pupil-features:
	$(PUPILAD) pupil-features

validate:
	$(PUPILAD) validate

train:
	$(PUPILAD) train

tau-bridge:
	$(PUPILAD) tau-bridge

lcei:
	$(PUPILAD) lcei

all: download preprocess features pupil-features validate

test:
	$(PYTHON) -m pytest -q

format:
	$(PYTHON) -m isort src tests scripts
	$(PYTHON) -m black src tests scripts
