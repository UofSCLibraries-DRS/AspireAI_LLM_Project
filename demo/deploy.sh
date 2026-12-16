#!/usr/bin/env bash
#
# deploy.sh: ship code changes to the Lighthouse demo on its EC2 instance.
#
# ---------------------------------------------------------------------------
# How to run it
# ---------------------------------------------------------------------------
#
# SSH into the instance, then run the script as the `ubuntu` user, the
# account the services run as and the owner of the checkout and venvs:
#
#   sudo -iu ubuntu bash -lc 'cd ~/AspireAI_LLM_Project && bash demo/deploy.sh'
#
# Options:
#
#   (none)            Pull main, then deploy everything.
#   --no-pull         Deploy the commit that is already checked out.
#                     Use this to redeploy, or to roll back (see below).
#   --frontend-only   Only copy the frontend to /var/www/html. No restarts.
#   -h, --help        Show this help.
#
# ---------------------------------------------------------------------------
# How the demo is laid out on the instance
# ---------------------------------------------------------------------------
#
#   Visitor ──HTTPS──> nginx   (HTTP redirects to HTTPS)
#                        ├─ /        static frontend from /var/www/html
#                        └─ /api/*   backend.service   127.0.0.1:3000  (FastAPI)
#                                      ├─> safechat.service  127.0.0.1:3001  (Rasa)
#                                      ├─> sgc.service       127.0.0.1:8001  (SafeGenChat)
#                                      ├─> PostgreSQL 17     port 5433  (RAG search)
#                                      └─> AWS Bedrock       (M14 and LLAMA models)
#
#   Only the backend is reachable from the internet, through /api/. SafeChat
#   and SGC listen on localhost and are called by the backend.
#
#   What                    Where
#   ----------------------  -------------------------------------------------
#   This repo (checkout)    /home/ubuntu/AspireAI_LLM_Project
#   Backend code and venv   demo/backend/        (.venv built by `uv sync`)
#   Backend settings        demo/backend/.env    (secrets; not in git)
#   SafeChat code and venv  demo/safechat/       (Python 3.8 Rasa venv)
#   SGC code and venv       /home/ubuntu/sgc     (its own repo, see below)
#   Visitor feedback        /home/ubuntu/feedback.jsonl  (FEEDBACK_PATH in .env)
#   Live frontend           /var/www/html        (copied from demo/frontend/)
#   Previous frontend       /var/www/html.bak    (kept by every deploy)
#   systemd units           /etc/systemd/system/{backend,safechat,sgc}.service
#   systemd drop-ins        /etc/systemd/system/backend.service.d/warmup.conf
#                           /etc/systemd/system/safechat.service.d/hardening.conf
#                           (copies of the files in demo/deployment/)
#   nginx site              /etc/nginx/conf.d/default.conf
#   TLS certificate         /etc/letsencrypt/  (renewed by certbot.timer)
#
# All three services run as `ubuntu` under systemd. Logs:
#
#   journalctl -u backend -u safechat -u sgc -n 100
#
# ---------------------------------------------------------------------------
# What this script does, and what it leaves alone
# ---------------------------------------------------------------------------
#
# A full deploy runs these steps, stopping at the first one that fails:
#
#   1. Pull main (fast-forward only; refuses if there are uncommitted changes).
#   2. Install the backend's exact locked dependencies (`uv sync --frozen`).
#   3. Run the backend's offline tests. They make no AWS calls.
#   4. Restart backend.service and safechat.service.
#   5. Copy the frontend to /var/www/html, keeping the old one as a backup.
#   6. Smoke-check the services and the public site. These never call
#      Bedrock, so they cost nothing.
#
# It never changes the systemd units, the nginx config, .env files, the
# database or the feedback file. SGC lives in its own repo, so this script
# doesn't update or restart it.
#
# ---------------------------------------------------------------------------
# Rolling back
# ---------------------------------------------------------------------------
#
# If a step fails, the script prints the commit that was live before the
# deploy and the command to go back to it. In general:
#
#   git -C ~/AspireAI_LLM_Project reset --hard <previous commit>
#   bash demo/deploy.sh --no-pull
#
# To put back only the previous frontend:
#
#   sudo rm -rf /var/www/html && sudo mv /var/www/html.bak /var/www/html

# Stop on any error (-e), on use of an unset variable (-u), and when any
# command in a pipeline fails (-o pipefail).
set -euo pipefail

# ===========================================================================
# Settings
# ===========================================================================

# The public address of the demo. Smoke checks at the end request it.
readonly SITE="https://lighthouse.chat.library.sc.edu"

# nginx serves the frontend from here. The previous version is kept beside it.
readonly WEB_ROOT="/var/www/html"
readonly WEB_BACKUP="/var/www/html.bak"

# Services on the instance. They listen on localhost only; nginx exposes the
# backend at /api/, and the rest are reached through the backend.
readonly BACKEND_URL="http://127.0.0.1:3000"
readonly SAFECHAT_URL="http://127.0.0.1:3001"
readonly SGC_URL="http://127.0.0.1:8001"

# ===========================================================================
# Command-line options
# ===========================================================================

# Print the comment block at the top of this file (everything up to the
# first line that doesn't start with "#"), without the leading "# ".
usage() {
    sed -n '2,/^[^#]/{/^#/!q; s/^# \{0,1\}//; p}' "${BASH_SOURCE[0]}"
}

pull=1
frontend_only=0
for arg in "$@"; do
    case "${arg}" in
        --no-pull) pull=0 ;;
        --frontend-only) frontend_only=1 ;;
        -h | --help) usage; exit 0 ;;
        *)
            echo "Unknown option: ${arg}" >&2
            echo "Usage: bash demo/deploy.sh [--no-pull] [--frontend-only] [--help]" >&2
            exit 2
            ;;
    esac
done

# ===========================================================================
# Paths
# ===========================================================================

# Work out the repo from where this script lives, so it can be run from any
# directory.
repo_root="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
demo="${repo_root}/demo"

# Remember what was live before this deploy, for the rollback message.
old_head="$(git -C "${repo_root}" rev-parse HEAD)"

# ===========================================================================
# Helpers
# ===========================================================================

# Print a heading for each step, so the output reads as a checklist.
step() { printf '\n==> %s\n' "$*"; }

# If any step fails, say how to get back to the commit that was live before.
on_error() {
    echo >&2
    echo "Deploy stopped at the step above." >&2
    echo "The commit before this deploy was ${old_head}. To go back to it:" >&2
    echo "  git -C ${repo_root} reset --hard ${old_head} && bash demo/deploy.sh --no-pull" >&2
}
trap on_error ERR

# Replace /var/www/html with the contents of demo/frontend.
#
# The current site is moved to /var/www/html.bak first (replacing the backup
# from the previous deploy), so there is always one version to fall back to.
# If the copy fails partway, the previous site is moved back into place.
# While the copy runs (well under a second for this small site), nginx
# serves whatever has been copied so far.
deploy_frontend() {
    local src="${demo}/frontend"

    if [[ ! -f "${src}/index.html" ]]; then
        echo "Error: ${src}/index.html does not exist." >&2
        return 1
    fi

    # Keep the current site as the backup.
    sudo rm -rf -- "${WEB_BACKUP}"
    if sudo test -e "${WEB_ROOT}"; then
        sudo mv -- "${WEB_ROOT}" "${WEB_BACKUP}"
    fi

    # Copy the new site in, putting the old one back if that fails.
    sudo mkdir -- "${WEB_ROOT}"
    if ! sudo cp -a -- "${src}/." "${WEB_ROOT}/"; then
        echo "Copy failed; restoring the previous site." >&2
        sudo rm -rf -- "${WEB_ROOT}"
        if sudo test -e "${WEB_BACKUP}"; then
            sudo mv -- "${WEB_BACKUP}" "${WEB_ROOT}"
        fi
        return 1
    fi

    echo "Frontend deployed to ${WEB_ROOT}. Previous site saved at ${WEB_BACKUP}."
}

# ===========================================================================
# 1. Pull the latest code
# ===========================================================================

if (( pull )); then
    step "Pulling latest code"

    # Refuse to deploy local edits by accident. Untracked files (such as .env
    # and venvs, which git ignores anyway) don't count.
    if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" ]]; then
        echo "Error: ${repo_root} has uncommitted changes. Commit or stash them first." >&2
        exit 1
    fi

    # --ff-only: never create a merge commit on the server. If the checkout
    # has diverged from GitHub, stop and let a person sort it out.
    git -C "${repo_root}" pull --ff-only
    echo "Was ${old_head}"
    echo "Now $(git -C "${repo_root}" rev-parse HEAD)"
fi

if (( ! frontend_only )); then

    # =======================================================================
    # 2. Install the backend's dependencies
    # =======================================================================

    # --frozen installs exactly what uv.lock pins, and fails rather than
    # resolving new versions on the server.
    step "Syncing backend dependencies"
    (cd "${demo}/backend" && uv sync --frozen)

    # =======================================================================
    # 3. Test the backend before restarting it
    # =======================================================================

    # These tests are offline: they make no AWS calls. If they fail, the
    # running services are left untouched. Some tests deliberately
    # trigger errors, so tracebacks in the output are normal when the
    # summary says OK.
    step "Running offline backend tests"
    (cd "${demo}/backend" && uv run --frozen python -m unittest discover -s tests -p 'test_*.py')

    # =======================================================================
    # 4. Restart the services that run code from this repo
    # =======================================================================

    # SafeChat takes a minute or two to load its model after a restart; the
    # smoke checks below wait for it.
    step "Restarting backend and SafeChat"
    sudo systemctl restart backend.service safechat.service
fi

# ===========================================================================
# 5. Deploy the frontend
# ===========================================================================

step "Deploying frontend"
deploy_frontend

# ===========================================================================
# 6. Smoke checks
# ===========================================================================

# The code is deployed at this point, so a failed check is reported instead
# of stopping the script: every check runs, then the summary says what failed.
trap - ERR
step "Smoke checks (no Bedrock calls)"
failed=0
ok()  { echo "  ok    $1"; }
bad() { echo "  FAIL  $1"; failed=1; }

# wait_for NAME URL SECONDS: pass once URL answers with a 2xx status, fail
# if it hasn't within SECONDS. Used for services that are still starting.
wait_for() {
    local name=$1 url=$2 deadline=$((SECONDS + $3))
    until curl -fsS -o /dev/null --max-time 5 "${url}"; do
        if (( SECONDS >= deadline )); then bad "${name} (no answer after $3s)"; return; fi
        sleep 2
    done
    ok "${name}"
}

# expect_status NAME URL STATUS: pass if URL answers with exactly STATUS.
expect_status() {
    local name=$1 url=$2 want=$3 got
    got="$(curl -s -o /dev/null --max-time 15 -w '%{http_code}' "${url}" || true)"
    if [[ "${got}" == "${want}" ]]; then ok "${name}"; else bad "${name} (got ${got}, want ${want})"; fi
}

if (( ! frontend_only )); then
    # The backend is up and every chatbot loaded. /models lists the chatbots
    # that initialized; a missing one means its config or credentials failed.
    wait_for "backend answers on 127.0.0.1:3000" "${BACKEND_URL}/models" 90
    models="$(curl -fsS --max-time 5 "${BACKEND_URL}/models" || true)"
    for id in SC M14 RAG SGC; do
        if grep -q "\"id\":\"${id}\"" <<<"${models}"; then ok "backend loaded ${id}"; else bad "backend loaded ${id}"; fi
    done

    # SafeChat (Rasa) only starts answering once its model has loaded.
    wait_for "SafeChat answers on 127.0.0.1:3001" "${SAFECHAT_URL}/" 180

    # One real question through the backend to SafeChat. SafeChat runs
    # entirely on this instance, so this checks the whole path without
    # calling Bedrock.
    sc_reply="$(curl -fsS --max-time 50 "${BACKEND_URL}/generate" \
        -H 'Content-Type: application/json' \
        -d '{"prompt":"hello","model":"SC"}' || true)"
    if grep -q '"text":"[^"]' <<<"${sc_reply}" && ! grep -q 'SafeChat error' <<<"${sc_reply}"; then
        ok "backend gets a SafeChat answer"
    else
        bad "backend gets a SafeChat answer"
    fi

    # SGC isn't restarted by this script, but the backend depends on it.
    wait_for "SGC health on 127.0.0.1:8001" "${SGC_URL}/health" 10
fi

# What visitors see: the page loads, the API is reachable through nginx, and
# SafeChat's own API is not exposed. nginx only forwards /api/ to the
# backend, so /safechat/... should fall through to the static site's 404.
expect_status "public site serves the frontend" "${SITE}/" 200
expect_status "public /api/ reaches the backend" "${SITE}/api/models" 200
expect_status "public /safechat/ stays closed" "${SITE}/safechat/version" 404

# ===========================================================================
# Summary
# ===========================================================================

echo
if (( failed )); then
    echo "Deployed, but some smoke checks failed. Logs: journalctl -u backend -u safechat -u sgc -n 100"
    exit 1
fi
echo "Deployed $(git -C "${repo_root}" rev-parse --short HEAD). All smoke checks passed."
if (( ! frontend_only )); then
    echo "To check M14, RAG and SGC (these call Bedrock), see the SGC section of demo/backend/README.md."
fi
