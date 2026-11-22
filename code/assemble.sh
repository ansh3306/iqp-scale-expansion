#!/bin/bash
# Assemble the paper from parts/, fill all numbers/tables/figures from the result files, compile (3 passes).
set -e
cd "$(dirname "$0")"
cat parts/p0_preamble.tex parts/p1_head.tex parts/p2_setting_old.tex parts/p2_rkhs.tex parts/p3.tex parts/p4.tex parts/p5.tex parts/p6.tex parts/p7.tex > paper_template.tex
python3 build_paper.py
cd out/paper
for i in 1 2 3; do pdflatex -interaction=nonstopmode paper.tex > build.log 2>&1 || true; done
grep -n "^!" paper.log | head -20 || true
grep -n "undefined\|multiply" paper.log | head -20 || true
grep -n "Overfull" paper.log | head -20 || true
grep -o "Output written on paper.pdf ([0-9]* pages" paper.log
