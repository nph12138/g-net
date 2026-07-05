#!/usr/bin/env bash
set -euo pipefail

OWNER="${GITHUB_OWNER:-nph12138}"
REPO="${GITHUB_REPO:-g-net}"
REMOTE_URL="https://github.com/${OWNER}/${REPO}.git"

if ! command -v git >/dev/null 2>&1; then
  echo "git is not installed or not on PATH." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is not installed or not on PATH." >&2
  exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Run this script from inside the g-net git repository." >&2
  exit 1
fi

echo "Target repository: ${OWNER}/${REPO}"
read -r -p "Create as private repository if it does not exist? [Y/n] " private_answer
case "${private_answer:-Y}" in
  n|N|no|NO|No) PRIVATE_JSON=false ;;
  *) PRIVATE_JSON=true ;;
esac

echo
echo "Paste a GitHub Personal Access Token with repo or Contents read/write permission."
read -r -s -p "GitHub token: " GITHUB_TOKEN
echo

if [ -z "${GITHUB_TOKEN}" ]; then
  echo "No token entered." >&2
  exit 1
fi

cleanup() {
  if [ -n "${ASKPASS_FILE:-}" ] && [ -f "${ASKPASS_FILE}" ]; then
    rm -f "${ASKPASS_FILE}"
  fi
  unset GITHUB_TOKEN
}
trap cleanup EXIT

api_get_code() {
  curl -sS -o /tmp/gnet_github_response.json -w "%{http_code}" \
    -H "Accept: application/vnd.github+json" \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "$1"
}

repo_code="$(api_get_code "https://api.github.com/repos/${OWNER}/${REPO}")"

if [ "${repo_code}" = "200" ]; then
  echo "Repository already exists: ${OWNER}/${REPO}"
elif [ "${repo_code}" = "404" ]; then
  echo "Repository does not exist; creating it now."
  create_code="$(curl -sS -o /tmp/gnet_github_create_response.json -w "%{http_code}" \
    -X POST \
    -H "Accept: application/vnd.github+json" \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/user/repos" \
    -d "{\"name\":\"${REPO}\",\"private\":${PRIVATE_JSON},\"auto_init\":false}")"

  if [ "${create_code}" != "201" ]; then
    echo "Failed to create repository. GitHub returned HTTP ${create_code}." >&2
    echo "Response saved at /tmp/gnet_github_create_response.json" >&2
    exit 1
  fi
  echo "Created repository: ${OWNER}/${REPO}"
else
  echo "Could not check repository. GitHub returned HTTP ${repo_code}." >&2
  echo "Response saved at /tmp/gnet_github_response.json" >&2
  exit 1
fi

git remote remove origin >/dev/null 2>&1 || true
git remote add origin "${REMOTE_URL}"

ASKPASS_FILE="$(mktemp)"
cat > "${ASKPASS_FILE}" <<'EOF'
#!/usr/bin/env sh
case "$1" in
  *Username*) printf '%s\n' "${GITHUB_OWNER}" ;;
  *Password*) printf '%s\n' "${GITHUB_TOKEN}" ;;
  *) printf '\n' ;;
esac
EOF
chmod 700 "${ASKPASS_FILE}"

echo "Pushing local main branch to ${REMOTE_URL}"
GITHUB_OWNER="${OWNER}" \
GITHUB_TOKEN="${GITHUB_TOKEN}" \
GIT_ASKPASS="${ASKPASS_FILE}" \
GIT_TERMINAL_PROMPT=0 \
git push -u origin main

echo
echo "Done: https://github.com/${OWNER}/${REPO}"
