#!/usr/bin/env python3
"""
IXI Dataset Multi-threaded Downloader
使用requests和 threading实现多线程下载
"""

import os
import sys
import time
import threading
import requests
from urllib.parse import urlparse

TARGET_DIR = "/data06/xiwenyu/med-ddpm/dataset/ixi"
os.chdir(TARGET_DIR)

# 下载链接
FILES = {
    "IXI-PD.tar": "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar",
    "IXI-MRA.tar": "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-MRA.tar",
}

CHUNKS = 8  # 8个线程

class ChunkDownloader(threading.Thread):
    def __init__(self, url, filename, start_byte, end_byte, chunk_id):
        super().__init__()
        self.url = url
        self.filename = filename
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.chunk_id = chunk_id
        self.part_file = f"{filename}.part{chunk_id}"

    def run(self):
        headers = {'Range': f'bytes={self.start_byte}-{self.end_byte}'}
        try:
            response = requests.get(self.url, headers=headers, stream=True, timeout=60)
            with open(self.part_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print(f"[OK] Chunk {self.chunk_id} finished")
        except Exception as e:
            print(f"[FAIL] Chunk {self.chunk_id}: {e}")

def download_with_chunks(filename, url, num_threads=8):
    """多线程下载一个文件"""
    print(f"\n[START] {filename} with {num_threads} threads")

    # 先发送HEAD请求获取文件大小
    response = requests.head(url)
    total_size = int(response.headers.get('Content-Length', 0))

    if total_size == 0:
        print(f"[ERROR] Cannot get file size for {filename}")
        return False

    print(f"[INFO] File size: {total_size / (1024*1024*1024):.2f} GB")

    # 检查是否已下载完成
    if os.path.exists(filename):
        existing_size = os.path.getsize(filename)
        if existing_size >= total_size * 0.99:
            print(f"[SKIP] {filename} already complete")
            return True

    # 计算每个chunk的大小
    chunk_size = total_size // num_threads
    threads = []

    for i in range(num_threads):
        start = i * chunk_size
        end = start + chunk_size - 1 if i < num_threads - 1 else total_size - 1
        t = ChunkDownloader(url, filename, start, end, i)
        t.start()
        threads.append(t)

    # 等待所有线程完成
    for t in threads:
        t.join()

    # 合并文件
    print(f"[MERGE] Combining chunks...")
    with open(filename, 'wb') as out:
        for i in range(num_threads):
            part_file = f"{filename}.part{i}"
            if os.path.exists(part_file):
                with open(part_file, 'rb') as f:
                    out.write(f.read())
                os.remove(part_file)

    print(f"[OK] {filename} download complete!")
    return True

def main():
    print("="*50)
    print("IXI Dataset Multi-threaded Downloader")
    print("="*50)

    for filename, url in FILES.items():
        download_with_chunks(filename, url, CHUNKS)

    print("\n[DONE] All downloads complete!")
    print("To extract: tar -xf IXI-*.tar")

if __name__ == "__main__":
    main()