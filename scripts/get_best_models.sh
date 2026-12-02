#!/usr/bin/env bash
# Download the more accurate tessdata_best models (~26 MB). PaperTrail uses ./tessdata_best automatically if present.
set -e
mkdir -p tessdata_best
for l in ben eng; do
  curl -L -o tessdata_best/$l.traineddata https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/$l.traineddata
done
curl -L -o tessdata_best/pdf.ttf https://raw.githubusercontent.com/tesseract-ocr/tessconfigs/main/pdf.ttf  # needed for searchable-PDF export
mkdir -p tessdata_best/configs
curl -L -o tessdata_best/configs/pdf https://raw.githubusercontent.com/tesseract-ocr/tessconfigs/main/configs/pdf
echo "done: tessdata_best/"
