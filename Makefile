PY := .venv/bin/python
export HF_HUB_OFFLINE := 1
export AMRNB_LIB := $(CURDIR)/cache/opencore-amr-0.1.6/amrnb/.libs/libopencore-amrnb.dylib

.NOTPARALLEL:
.PHONY: setup inputs test extract score run verify
setup:
	uv venv --python 3.12 --allow-existing .venv
	uv pip install --python $(PY) -r requirements.lock
	sh build-amr.sh

inputs:
	$(PY) -m room_or_screen.fetch

test:
	$(PY) -m unittest discover -s tests -v

extract:
	$(PY) -m room_or_screen.features train,clean,mulaw,g722,opus,band test,band,mulaw,g722,opus,amr fresh,amr,band,mulaw check,mulaw,band

score:
	$(PY) -m room_or_screen.train
	$(PY) -m room_or_screen.evaluate
	$(PY) -m room_or_screen.followup

verify:
	$(PY) -m room_or_screen.verify

run: inputs test extract score verify
