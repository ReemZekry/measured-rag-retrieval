PY ?= python3
.PHONY: all corpus index retrieval generation ragas report clean
all: index retrieval generation ragas report

corpus:     ## fetch the job postings from the public ATS job boards
	$(PY) src/fetch_corpus.py

index:      ## chunk the fetched postings and embed them
	$(PY) src/corpus.py
	$(PY) src/build_index.py

retrieval:  ## run the three retrieval pipelines over the 60-question set
	$(PY) src/evaluate_retrieval.py

generation: ## answer every question from the retrieved passages
	$(PY) src/generate.py

ragas:      ## score the answers with RAGAS
	$(PY) src/ragas_eval.py

report:     ## write results/results.md and the chart
	$(PY) src/report.py
	$(PY) src/chart.py

clean:
	rm -rf data/index results/*.jsonl results/*.json
