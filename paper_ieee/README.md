# IEEE paper

This directory contains the IEEE conference manuscript **"VeriCypher:
Named-Entity Verification for LLM Text-to-Cypher Generation"**.

## Prerequisites

Install a TeX distribution that provides:

- `latexmk`
- `pdflatex`
- BibTeX
- the standard LaTeX packages imported by `text/paper-main.tex`

A full TeX Live or MacTeX installation includes these tools and packages. The
IEEE document class is bundled as `text/IEEEtran.cls`, so it does not need to
be installed separately.

## Compile the paper

From the repository root, run:

```bash
make -C paper_ieee pdf
```

Alternatively, from this directory, run:

```bash
make pdf
```

The Makefile runs `latexmk`, which invokes LaTeX and BibTeX as needed until the
references and citations are resolved. A successful build produces:

```text
paper_ieee/text/paper-main.pdf
```

## Clean generated files

Remove auxiliary build files while keeping the generated PDF:

```bash
make -C paper_ieee clean
```

Remove auxiliary build files and `paper-main.pdf`:

```bash
make -C paper_ieee distclean
```

## Source layout

- `text/paper-main.tex` — manuscript entry point
- `text/paper-main-bib.bib` — bibliography database
- `text/IEEEtran.cls` — bundled IEEE conference document class
- `text/figs/` — figures referenced by the manuscript
- `Makefile` — build and cleanup commands

If compilation reports a missing `.sty` file, install the corresponding
package through your TeX distribution and rerun the build command.
