.PHONY: test synthetic live wiki
test:
	python -m pytest -q
synthetic:
	python scripts/run_pipeline.py --synthetic
live:
	python scripts/run_pipeline.py
wiki:
	python scripts/resolve_wiki_titles.py
