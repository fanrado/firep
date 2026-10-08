# Build the quasi-3D tech note from the figures and macros the recipes made
# (../Snakefile: q3d_plots, q3d_frplots).

DOC      := quasi3d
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
