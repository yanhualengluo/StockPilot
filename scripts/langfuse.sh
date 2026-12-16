#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p .runtime
P=$(.venv/bin/python -c 'from pathlib import Path; import pgserver; print(Path(pgserver.__file__).parent/"pginstall/bin")')
D=$PWD/.runtime/lf-pg
if [[ ! -e .runtime/lf-server.env ]];then
 openssl rand -hex 18 > .runtime/lf-pw
 cat >.runtime/lf-server.env <<EOF
DATABASE_URL=postgresql://postgres:$(cat .runtime/lf-pw)@127.0.0.1:15448/postgres
NEXTAUTH_URL=http://127.0.0.1:13071
NEXTAUTH_SECRET=$(openssl rand -hex 30)
SALT=$(openssl rand -hex 30)
ENCRYPTION_KEY=$(openssl rand -hex 32)
TELEMETRY_ENABLED=false
NEXT_TELEMETRY_DISABLED=1
LANGFUSE_INIT_ORG_ID=sp-org
LANGFUSE_INIT_ORG_NAME=StockPilot
LANGFUSE_INIT_PROJECT_ID=stockpilot
LANGFUSE_INIT_PROJECT_NAME=StockPilot
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(openssl rand -hex 16)
LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(openssl rand -hex 16)
LANGFUSE_INIT_USER_EMAIL=operator@stockpilot.local
LANGFUSE_INIT_USER_NAME=operator
LANGFUSE_INIT_USER_PASSWORD=$(openssl rand -hex 20)
HOSTNAME=127.0.0.1
PORT=13071
EOF
 echo 'LANGFUSE_BASE_URL=http://127.0.0.1:13071' >.runtime/lf-client.env
 sed -n 's/^LANGFUSE_INIT_PROJECT_\(.*_KEY=\)/LANGFUSE_\1/p' .runtime/lf-server.env >>.runtime/lf-client.env
fi
if [[ ! -f "$D/PG_VERSION" ]];then "$P"/initdb -D "$D" -A scram-sha-256 --pwfile=.runtime/lf-pw -U postgres --no-locale -E UTF8;fi
if ! "$P"/pg_ctl -D "$D" status >/dev/null; then "$P"/pg_ctl -D "$D" -o "-p 15448 -h 127.0.0.1 -k $D" -l "$D/service.log" start;fi
exec docker run --rm --network host --env-file .runtime/lf-server.env --name stockpilot-lf docker.io/langfuse/langfuse:2
