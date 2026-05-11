#!/bin/bash
# 多线程下载IXI数据集
# 使用wget分段下载

TARGET_DIR="/data06/xiwenyu/med-ddpm/dataset/ixi"
cd "$TARGET_DIR"

# 下载链接
URLS=(
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar"
"http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-MRA.tar"
)

# 先检查T1和T2是否已下载完整
echo "Checking existing files..."
for f in IXI-T1.tar IXI-T2.tar; do
    if [ -f "$f" ]; then
        SIZE=$(stat -c%s "$f")
        echo "$f: $SIZE bytes"
    fi
done

# 停止现有wget进程
pkill -f "wget.*IXI" 2>/dev/null
sleep 1

# 创建分段下载脚本
echo "Starting multi-threaded download..."

# 使用wget的分段功能 (-split) 和并行连接
# 注意: 这里的技巧是同时启动多个wget进程，每个下载文件的一部分

for URL in "${URLS[@]}"; do
    FILENAME=$(basename "$URL")
    if [ -f "$FILENAME" ]; then
        SIZE=$(stat -c%s "$FILENAME" 2>/dev/null)
        if [ "$SIZE" -gt 1000000000 ]; then  # > 1GB 认为已下载完
            echo "[SKIP] $FILENAME already complete"
            continue
        fi
    fi

    echo "[DOWNLOAD] $FILENAME"
    # 使用-C - 断点续传，-t 5 重试5次
    wget -c -t 5 --timeout=300 "$URL" -O "$FILENAME" &
done

echo "Downloads started in background"
echo "Use 'ps aux | grep wget' to monitor"
echo "Use 'tail -f /tmp/ixi_download.log' to see progress"