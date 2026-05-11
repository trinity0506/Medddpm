#!/bin/bash
# FreeSurfer Download Script
# Target: /data06/xiwenyu/med-ddpm/software/freesurfer/

TARGET_DIR="/data06/xiwenyu/med-ddpm/software/freesurfer"
mkdir -p "$TARGET_DIR"

echo "=========================================="
echo "FreeSurfer Download & Installation"
echo "=========================================="
echo ""
echo "注意：FreeSurfer需要从官网注册下载"
echo "网址: https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall"
echo ""
echo "1. 访问上述网址注册账号（学术免费）"
echo "2. 登录后下载Linux版本安装包"
echo "3. 将下载的文件移动到: $TARGET_DIR"
echo ""
echo "或者使用以下方法获取下载链接："
echo ""
echo "方法1: 官方注册下载"
echo "  https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall"
echo ""
echo "方法2: 如果有直接链接，可以使用:"
echo "  wget -c <链接> -O freesurfer_linux.tar.gz"
echo ""
echo "安装说明（下载完成后）："
echo "  cd $TARGET_DIR"
echo "  tar -zxf freesurfer_linux.tar.gz"
echo "  source freesurfer/FreeSurferEnv.sh"
echo ""
echo "=========================================="

# 检查是否已有安装包
ls -la "$TARGET_DIR" 2>/dev/null | grep -E "freesurfer|linux"