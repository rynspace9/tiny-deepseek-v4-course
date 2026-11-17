# 微型 DeepSeek-V4 学习课程

从 `index.html` 打开课程网页；11 本原始 Notebook 位于仓库根目录，每节网页也提供 Google Drive 原文件链接。

本项目是教学实现，模型随机初始化，官方机制与教学简化的区别见 [AUDIT.md](AUDIT.md)。当前默认 2,005,738 参数。

在本机 `python3 -m http.server 8000`，打开 `http://localhost:8000`。公式渲染使用 MathJax CDN，需要联网；无法加载时可查看原始公式。无需构建。

验证范围为 Linux CPU；MPS/CUDA 和实际 Jupyter/Colab 内核未实测。Drive 链接遵循原权限，不会因仓库访问权限自动共享。
