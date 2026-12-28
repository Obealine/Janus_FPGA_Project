# 上传到 GitHub

请在本目录执行命令，不要在上级 `D:\Oliver\语义通信` 目录执行 `git add .`。

```powershell
Set-Location D:\Oliver\语义通信\Janus_FPGA_Project
git init
git branch -M main
git add .
git status
git commit -m "Initial Janus FPGA project"
git remote add origin https://github.com/<用户名>/<仓库名>.git
git push -u origin main
```

如果已经配置过远程仓库，可以使用：

```powershell
git remote set-url origin https://github.com/<用户名>/<仓库名>.git
git push -u origin main
```

GitHub 认证建议使用 SSH 或 Personal Access Token。模型权重和 Vivado 产物
已在 `.gitignore` 中排除。单个文件超过 GitHub 限制时，需要使用 Git LFS。
