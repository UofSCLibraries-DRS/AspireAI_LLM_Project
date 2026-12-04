#!/usr/bin/env bash
# Deploy code changes to the Lighthouse demo on the EC2 instance. Run as the
# user that owns the checkout and the venvs. This uses the systemd units and
# nginx config already installed on the server and never changes them.
#
#   bash demo/deploy.sh                 # pull main, then deploy everything
#   bash demo/deploy.sh --no-pull        # deploy the commit that's checked out
#   bash demo/deploy.sh --frontend-only  # only copy the frontend to /var/www/html
#
# Full deploy: pull, sync the backend venv, run the offline backend tests,
# restart backend and SafeChat, deploy the frontend, run smoke checks. The smoke
# checks never call Bedrock. SGC lives in its own repo, so this doesn't update
# or restart it.
set -euo pipefail

usage() { echo "Usage: bash demo/deploy.sh [--no-pull] [--frontend-only]" >&2; exit 2; }

pull=1
frontend_only=0
for arg in "$@"; do
    case "${arg}" in
        --no-pull) pull=0 ;;
        --frontend-only) frontend_only=1 ;;
        *) usage ;;
    esac
done

repo_root="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
demo="${repo_root}/demo"
site="https://lighthouse.chat.library.sc.edu"
web_root="/var/www/html"
web_backup="/var/www/html.bak"
old_head="$(git -C "${repo_root}" rev-parse HEAD)"

step() { printf '\n==> %s\n' "$*"; }

on_error() {
    echo >&2
    echo "Deploy stopped at the step above." >&2
    echo "The commit before this deploy was ${old_head}. To go back to it:" >&2
    echo "  git -C ${repo_root} reset --hard ${old_head} && bash demo/deploy.sh --no-pull" >&2
}
trap on_error ERR

# Replace /var/www/html with demo/frontend, keeping the previous site in
# /var/www/html.bak. If the copy fails, the previous site is put back.
deploy_frontend() {
    local src="${demo}/frontend"
    if [[ ! -f "${src}/index.html" ]]; then
        echo "Error: ${src}/index.html does not exist." >&2
        return 1
    fi
    sudo rm -rf -- "${web_backup}"
    if sudo test -e "${web_root}"; then
        sudo mv -- "${web_root}" "${web_backup}"
    fi
    sudo mkdir -- "${web_root}"
    if ! sudo cp -a -- "${src}/." "${web_root}/"; then
        echo "Copy failed; restoring the previous site." >&2
        sudo rm -rf -- "${web_root}"
        if sudo test -e "${web_backup}"; then
            sudo mv -- "${web_backup}" "${web_root}"
        fi
        return 1
    fi
    echo "Frontend deployed to ${web_root}. Previous site saved at ${web_backup}."
}

if (( pull )); then
    step "Pulling latest code"
    if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" ]]; then
        echo "Error: ${repo_root} has uncommitted changes. Commit or stash them first." >&2
        exit 1
    fi
    git -C "${repo_root}" pull --ff-only
    echo "Was ${old_head}"
    echo "Now $(git -C "${repo_root}" rev-parse HEAD)"
fi

if (( ! frontend_only )); then
    step "Syncing backend dependencies"
    (cd "${demo}/backend" && uv sync --frozen)

    step "Running offline backend tests"
    (cd "${demo}/backend" && uv run --frozen python -m unittest discover -s tests -p 'test_*.py')

    step "Restarting backend and SafeChat"
    sudo systemctl restart backend.service safechat.service
fi

step "Deploying frontend"
deploy_frontend

trap - ERR
step "Smoke checks (no Bedrock calls)"
failed=0
ok()  { echo "  ok    $1"; }
bad() { echo "  FAIL  $1"; failed=1; }

# Wait until a URL answers with a 2xx status, for up to $3 seconds.
wait_for() {
    local name=$1 url=$2 deadline=$((SECONDS + $3))
    until curl -fsS -o /dev/null --max-time 5 "${url}"; do
        if (( SECONDS >= deadline )); then bad "${name} (no answer after $3s)"; return; fi
        sleep 2
    done
    ok "${name}"
}

# Expect an exact HTTP status from a URL.
expect_status() {
    local name=$1 url=$2 want=$3 got
    got="$(curl -s -o /dev/null --max-time 15 -w '%{http_code}' "${url}" || true)"
    if [[ "${got}" == "${want}" ]]; then ok "${name}"; else bad "${name} (got ${got}, want ${want})"; fi
}

if (( ! frontend_only )); then
    wait_for "backend answers on 127.0.0.1:3000" http://127.0.0.1:3000/models 90
    models="$(curl -fsS --max-time 5 http://127.0.0.1:3000/models || true)"
    for id in SC M14 RAG SGC; do
        if grep -q "\"id\":\"${id}\"" <<<"${models}"; then ok "backend loaded ${id}"; else bad "backend loaded ${id}"; fi
    done

    # Rasa only starts answering once its model has loaded.
    wait_for "SafeChat answers on 127.0.0.1:3001" http://127.0.0.1:3001/ 180
    sc_reply="$(curl -fsS --max-time 50 http://127.0.0.1:3000/generate \
        -H 'Content-Type: application/json' \
        -d '{"prompt":"hello","model":"SC"}' || true)"
    if grep -q '"text":"[^"]' <<<"${sc_reply}" && ! grep -q 'SafeChat error' <<<"${sc_reply}"; then
        ok "backend gets a SafeChat answer"
    else
        bad "backend gets a SafeChat answer"
    fi

    wait_for "SGC health on 127.0.0.1:8001" http://127.0.0.1:8001/health 10
fi

expect_status "public site serves the frontend" "${site}/" 200
expect_status "public /api/ reaches the backend" "${site}/api/models" 200
expect_status "public /safechat/ stays closed" "${site}/safechat/version" 404

echo
if (( failed )); then
    echo "Deployed, but some smoke checks failed. Logs: journalctl -u backend -u safechat -u sgc -n 100"
    exit 1
fi
echo "Deployed $(git -C "${repo_root}" rev-parse --short HEAD). All smoke checks passed."
if (( ! frontend_only )); then
    echo "To check M14, RAG and SGC (these call Bedrock), see the SGC section of demo/backend/README.md."
fi
