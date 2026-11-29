# Stage 2 paper (EMNLP/ACL template)

Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Figures are TikZ/pgfplots sources in `figures/*.tex`, compiled with the paper (no external image files).
`main.pdf` is the submitted build.
Switch `\usepackage[final]{acl}` to `[review]` for an anonymous version.
