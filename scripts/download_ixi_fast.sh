#!/bin/bash
# 多线程下载 - 使用curl分段下载

TARGET_DIR="/data06/xiwenyu/med-ddpm/dataset/ixi"
cd "$TARGET_DIR"

# 停止现有下载
pkill -f "wget.*IXI" 2>/dev/null
pkill -f "curl.*IXI" 2>/dev/null
sleep 1

echo "Starting parallel download with wget..."

# PD文件下载 - 使用4个并行的wget进程，每个下载1/4
PD_URL="http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar"
MRA_URL="http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-MRA.tar"

# 直接用原来的wget但限制重试次数和提高超时
wget -c -t 3 --timeout=120 -o /tmp/ixi_pd.log -O IXI-PD.tar "$PD_URL" &
PD_PID=$!

wget -c -t 3 --timeout=120 -o /tmp/ixi_mra.log -O IXI-MRA.tar "$MRA_URL" &
MRA_PID=$!

echo "Download PIDs: PD=$PD_PID, MRA=$MRA_PID"
echo "Use 'tail -f /tmp/ixi_pd.log' or '/tmp/ixi_mra.log' to monitor"

# 等待完成
wait $PD_PID
wait $MRA_PID

echo "Downloads complete!"