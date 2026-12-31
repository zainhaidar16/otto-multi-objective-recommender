PYTHON ?= python3
export PYTHONPATH := src

setup:
	$(PYTHON) -m pip install -r requirements-dev.txt
download:
	$(PYTHON) scripts/download_data.py --source kaggle
prepare:
	$(PYTHON) -m otto_recsys.cli prepare
valid-matrices:
	$(PYTHON) -m otto_recsys.cli matrices --which valid
validation-data:
	$(PYTHON) -m otto_recsys.cli validation-data
train:
	$(PYTHON) -m otto_recsys.cli train
full-matrices:
	$(PYTHON) -m otto_recsys.cli matrices --which full
predict:
	$(PYTHON) -m otto_recsys.cli predict
all:
	$(PYTHON) -m otto_recsys.cli all
test:
	$(PYTHON) -m pytest tests/ -q
