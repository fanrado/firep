# Build the sub-pitch tech note.  It shares the FR names and figures of ../note.

DOC      := subpitch
SECTIONS := $(wildcard sections/*.tex)

.PHONY: pdf clean

pdf: $(DOC).pdf

$(DOC).pdf: $(DOC).tex $(SECTIONS) ../note/names.tex
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	@echo "built $(DOC).pdf"

clean:
	rm -f $(DOC).aux $(DOC).log $(DOC).out $(DOC).toc $(DOC).pdf
