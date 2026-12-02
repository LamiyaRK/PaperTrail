#!/usr/bin/env bash
# Fetches the benchmark data, Bangla/English OCR models and a Bengali font (none are redistributed in this package).
set -e
mkdir -p data tessdata data/fonts
git clone --depth 1 https://github.com/saralall/image-Processing-suite.git data/suite   # H-DIBCO 2014/2016/2018 images + ground truth
for l in ben eng; do curl -L -o tessdata/$l.traineddata https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/$l.traineddata; done
curl -L -o data/fonts/NotoSansBengali.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansbengali/NotoSansBengali%5Bwdth%2Cwght%5D.ttf"
echo "done. Dataset path: data/suite/data (images/ and gt/)"
