FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# 只先装依赖，利用 Docker 缓存；源码运行时通过只读卷挂载，改代码不用重打镜像
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 最小权限：用非 root 用户运行，防止容器内任意提权
RUN useradd -m agentuser && mkdir -p /workspace && chown agentuser:agentuser /workspace
USER agentuser

CMD ["python", "/app/main.py"]
