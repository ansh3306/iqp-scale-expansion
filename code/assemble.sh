#!/usr/bin/env bash
# Assemble the paper from parts/, fill all numbers/tables/figures from the result files, compile (3 passes).
set -euo pipefail
cd "$(dirname "$0")"

cat parts/p0_preamble.tex parts/p1_head.tex parts/p2_setting_old.tex parts/p2_rkhs.tex \
    parts/p3.tex parts/p4.tex parts/p5.tex parts/p6.tex parts/p7.tex > paper_template.tex
python3 build_paper.py

cd out/paper
for i in 1 2 3; do
  if ! pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log 2>&1; then
    echo "pdflatex failed on pass $i:" >&2
    tail -n 40 build.log >&2
    exit 1
  fi
done

if grep -q "^!" paper.log; then
  grep -n "^!" paper.log | head -20 >&2
  exit 1
fi
grep -n "undefined\|multiply" paper.log | head -20 || true
grep -n "Overfull" paper.log | head -20 || true
grep -o "Output written on paper.pdf ([0-9]* pages" paper.log
