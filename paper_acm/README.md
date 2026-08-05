# ACM paper for WSDM 2027

This directory contains a fresh ACM-format manuscript for continued
VeriCypher research. The existing `paper_ieee/` publication snapshot remains
separate and unchanged.

The manuscript follows the WSDM 2027 full-paper call and the ACM conference
proceedings template:

- WSDM 2027 call: <https://wsdm-conference.org/2027/cffp.html>
- ACM proceedings template: <https://www.acm.org/publications/proceedings-template>
- Production `acmart` package: <https://ctan.org/pkg/acmart>

The rules below were checked on 2026-08-05. Recheck the WSDM call before
submission in case the organizers publish updates.

## WSDM 2027 submission format

The review manuscript uses the exact class options required by the call:

```latex
\documentclass[sigconf,anonymous,review]{acmart}
```

For a full-paper submission:

- use English and submit a self-contained PDF;
- keep the paper anonymous, including citations and discussion that could
  reveal authorship;
- use at most nine pages for the paper body, figures, tables, and appendices;
- references and the Ethical Considerations section do not count toward that
  nine-page limit;
- place Ethical Considerations immediately before the references;
- embed every non-standard font in the submitted PDF;
- keep anonymous supplementary repositories and materials optional to review.

The abstract deadline is 2026-08-17 and the paper deadline is 2026-08-24,
both at 23:59 Anywhere on Earth.

WSDM requires original work and prohibits concurrent submission. A new paper
building on the ICDM manuscript must clearly identify and cite the prior work,
and its research contribution must be genuinely new.

## Prerequisites

Install:

- GNU Make;
- `latexmk`, `pdflatex`, and BibTeX;
- a current TeX Live, MacTeX, or MiKTeX distribution containing `acmart` and
  `ACM-Reference-Format.bst`.

Check that the ACM class and bibliography style are available:

```bash
kpsewhich acmart.cls
kpsewhich ACM-Reference-Format.bst
```

Update the `acmart` package before final submission so the manuscript uses the
current production release from ACM/CTAN.

## Compile the paper

From the repository root:

```bash
make -C paper_acm pdf
```

Or from this directory:

```bash
make pdf
```

The generated review PDF is:

```text
paper_acm/text/paper-main.pdf
```

## Clean generated files

Keep the PDF but remove auxiliary files:

```bash
make -C paper_acm clean
```

Remove the PDF and all auxiliary files:

```bash
make -C paper_acm distclean
```

## Before submission

- Replace all `TODO` markers with final content.
- Add the real submission ID only after CMT assigns it.
- Generate accurate ACM Computing Classification System concepts at
  <https://dl.acm.org/ccs>.
- Confirm that the PDF is anonymous and contains no identifying metadata.
- Count the body through appendices against the nine-page limit; references
  and Ethical Considerations may use additional pages.
- Inspect the uploaded PDF in CMT after submission.
- Keep the full author list in CMT even though the PDF is anonymous.
- If accepted, add author affiliations, ORCID identifiers, rights-management
  metadata, DOI, ISBN, and conference metadata supplied by ACM.

## Source layout

- `text/paper-main.tex` — WSDM review-manuscript entry point
- `text/paper-main-bib.bib` — starter bibliography
- `Makefile` — build and cleanup commands

LaTeX auxiliary files are ignored by Git. The compiled `paper-main.pdf` is
intentionally not ignored so it can be reviewed or committed when required.
