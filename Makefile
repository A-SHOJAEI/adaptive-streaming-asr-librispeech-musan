PIP ?= .venv/bin/pip
SHELL := /bin/bash

VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
CONFIG ?= configs/smoke.yaml
PYTHONPATH ?= src

.PHONY: setup data train eval report all

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	./scripts/bootstrap_venv.sh

data: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m asr_streaming.cli data --config $(CONFIG)

train: data
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m asr_streaming.cli train --config $(CONFIG)

eval: train
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m asr_streaming.cli eval --config $(CONFIG)

report: eval
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m asr_streaming.cli report --config $(CONFIG)

all: report
