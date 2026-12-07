#!/bin/sh
# 產生 Langfuse 用的隨機密碼，寫進 infra/langfuse/.env（不進 git）。檔案已存在就不動。
set -eu
cd "$(dirname "$0")"
[ -f .env ] && { echo "infra/langfuse/.env 已存在，不覆蓋"; exit 0; }
umask 077
pg=$(openssl rand -hex 24); minio=$(openssl rand -hex 24)
cat > .env <<ENV
POSTGRES_PASSWORD=$pg
DATABASE_URL=postgresql://postgres:$pg@postgres:5432/postgres
SALT=$(openssl rand -hex 32)
ENCRYPTION_KEY=$(openssl rand -hex 32)
NEXTAUTH_SECRET=$(openssl rand -hex 32)
CLICKHOUSE_PASSWORD=$(openssl rand -hex 24)
REDIS_AUTH=$(openssl rand -hex 24)
MINIO_ROOT_PASSWORD=$minio
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=$minio
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=$minio
LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY=$minio
ENV
echo "寫好 infra/langfuse/.env（權限 600）"
