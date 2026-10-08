# Build the Garfield / MCMC-tune tech note from the figures and macros the
# recipes made (../garfield.smk: gf_average).

DOC      := garfield
SECTIONS := $(wildcard sections/*.tex)
FIGTEX   := $(wildcard figs/*.tex)

.PHONY: pdf clean

pdf: $(DOC).pdf

$(DOC).pdf: $(DOC).tex $(SECTIONS) $(FIGTEX) ../note/names.tex
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	@echo "built $(DOC).pdf"

clean:
	rm -f $(DOC).aux $(DOC).log $(DOC).out $(DOC).toc $(DOC).pdf
