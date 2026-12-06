# Build the report: regenerate numbers from results/, then LaTeX + BibTeX.
PAPER = main
PY ?= python3

.PHONY: all clean numbers
all: $(PAPER).pdf

numbers:
	cd .. && $(PY) analysis/make_numbers.py

$(PAPER).pdf: numbers $(PAPER).tex ref.bib sig-alternate.cls
	-pdflatex -interaction=nonstopmode $(PAPER) > /dev/null
	-bibtex $(PAPER) > /dev/null
	-pdflatex -interaction=nonstopmode $(PAPER) > /dev/null
	-pdflatex -interaction=nonstopmode $(PAPER) | grep -E "Warning|Error|Output written" || true

clean:
	rm -f *.aux *.bbl *.blg *.log *.out $(PAPER).pdf
