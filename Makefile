.PHONY: doctor metadata names splits audio noise images registry priors smartwilds weights adaption checks health test lint

PY := .venv/bin/python

doctor:
	$(PY) -m ooty_data doctor

metadata:
	$(PY) -m ooty_data metadata

names:
	$(PY) -m ooty_data names

splits:
	$(PY) -m ooty_data splits

audio:
	$(PY) -m ooty_data animalclap
	$(PY) -m ooty_data gbif sounds
	$(PY) -m ooty_data insectset
	$(PY) -m ooty_data birdclef

noise:
	$(PY) -m ooty_data esc50

images:
	$(PY) -m ooty_data wcs
	$(PY) -m ooty_data lila
	$(PY) -m ooty_data inat

registry:
	$(PY) -m ooty_data gbif fallback

priors:
	$(PY) -m ooty_data iucn
	$(PY) -m ooty_data dem

smartwilds:
	$(PY) -m ooty_data smartwilds

weights:
	$(PY) -m ooty_data weights

adaption:
	$(PY) -m ooty_data adaption estimate

checks:
	$(PY) -m ooty_data checks

health:
	$(PY) -m ooty_data health

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check ooty_data tests
