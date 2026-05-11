#!/bin/bash
# IXI Dataset Download Script
# Target: /data06/xiwenyu/med-ddpm/dataset/ixi/

TARGET_DIR="/data06/xiwenyu/med-ddpm/dataset/ixi"
mkdir -p "$TARGET_DIR"

# 官方下载链接
URLS=(
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar"
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar"
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-MRA.tar"
)

FILENAMES=(
"IXI-T1.tar"
"IXI-T2.tar"
"IXI-PD.tar"
"IXI-MRA.tar"
)

echo "=========================================="
echo "IXI Dataset Download"
echo "=========================================="
echo "Target directory: $TARGET_DIR"
echo ""

cd "$TARGET_DIR"

for i in "${!URLS[@]}"; do
    URL="${URLS[$i]}"
    FILENAME="${FILENAMES[$i]}"

    if [ -f "$FILENAME" ]; then
        echo "[SKIP] $FILENAME already exists"
        continue
    fi

    echo "[DOWNLOAD] $FILENAME"
    echo "  URL: $URL"
    wget -c "$URL" -O "$FILENAME" --timeout=300
    RESULT=$?

    if [ $RESULT -eq 0 ]; then
        echo "[OK] $FILENAME downloaded"
    else
        echo "[FAIL] $FILENAME download failed"
    fi
    echo ""
done

echo "=========================================="
echo "Download complete!"
echo "Files saved in: $TARGET_DIR"
echo ""
echo "To extract:"
echo "  for f in *.tar; do tar -xf \$f; done"
echo "=========================================="