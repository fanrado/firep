# Build the diffusion-from-data note from the figures and macros the
# recipes made (../Snakefile).

DOC      := dfd
SECTIONS := $(wildcard sections/*.tex)
FIGTEX   := $(wildcard figs/*.tex)

.PHONY: pdf clean

pdf: $(DOC).pdf

$(DOC).pdf: $(DOC).tex $(SECTIONS) $(FIGTEX)
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	pdflatex -interaction=nonstopmode $(DOC).tex >/dev/null
	@echo "built $(DOC).pdf"

clean:
	rm -f $(DOC).aux $(DOC).log $(DOC).out $(DOC).toc $(DOC).pdf
