TEX_DIR := text
MAIN := paper-main
LATEXMK_ENV := env -u LC_ALL -u LC_CTYPE -u LANG
LATEXMK := latexmk
AUX_FILES := $(TEX_DIR)/$(MAIN).bbl

.PHONY: all pdf clean distclean

all: pdf

pdf:
	cd $(TEX_DIR) && $(LATEXMK_ENV) $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -file-line-error $(MAIN).tex

clean:
	cd $(TEX_DIR) && $(LATEXMK_ENV) $(LATEXMK) -c $(MAIN).tex
	$(RM) $(AUX_FILES)

distclean:
	cd $(TEX_DIR) && $(LATEXMK_ENV) $(LATEXMK) -C $(MAIN).tex
	$(RM) $(AUX_FILES)
