# IEEE Paper

This directory contains the manuscript for **"VeriCypher: Named-Entity
Verification for LLM Text-to-Cypher Generation"** in the IEEE conference
two-column format using the bundled `IEEEtran.cls` template.

Build the IEEE-formatted manuscript locally from the repository root:

```bash
make -C paper_ieee pdf
```

The generated PDF is written to:

```text
paper_ieee/text/paper-main.pdf
```

The original IEEE sample template is kept as:

```text
paper_ieee/text/IEEE-conference-template-062824.tex
```

Requirements:

- A TeX distribution with `latexmk`, `pdflatex`, and `bibtex`
- The bundled `IEEEtran.cls` in `paper_ieee/text/`

Cleanup commands:

```bash
make -C paper_ieee clean      # remove auxiliary files
make -C paper_ieee distclean  # remove auxiliary files and the generated PDF
```
