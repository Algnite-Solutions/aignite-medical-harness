#!/bin/bash
# Reuse the existing operator account. Never put a token/password in argv.
set -euo pipefail
umask 077

repo='Algnite-Solutions/aignite-medical-harness'
ci_user='leahai'
ci_home='/Users/leahai'
runner_version='2.338.2'
runner_sha='25a065af409ffa317ab4d5a3b614dd15fc9c40f2172bc1b35a1b1258e919a388'
runner_url="https://github.com/actions/runner/releases/download/v${runner_version}/actions-runner-osx-arm64-${runner_version}.tar.gz"

[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo 'Requires Apple Silicon macOS.' >&2; exit 2; }
[[ $(id -un) == "$ci_user" && $EUID != 0 ]] || { echo "Run as $ci_user, without sudo." >&2; exit 2; }
[[ $# == 2 && $1 == '--docker-socket' && -S $2 ]] || { echo 'Usage: bash scripts/setup_mini_runner.sh --docker-socket /absolute/docker.sock' >&2; exit 2; }
socket=$2
[[ $socket == /* && $socket != *$'\n'* ]] || exit 2
[[ $(gh api "repos/$repo" --jq .visibility) == private ]] || { echo 'Repository must be private before registration.' >&2; exit 2; }
# The trusted coordinator shares this account's host permissions. Workload
# containers must never receive the Docker socket, host HOME or CI credentials.
export DOCKER_HOST="unix://$socket"
/usr/local/bin/docker info --format '{{.OSType}}/{{.Architecture}}'
test -r /Volumes/nas-data/processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/manifest.json
runtime="$ci_home/ama-ci-runtime"
[[ ! -L $runtime && ! -L $runtime/actions-runner && ! -L $runtime/venv ]] || exit 2
mkdir -p "$runtime/actions-runner"
chmod 700 "$runtime" "$runtime/actions-runner"
if [[ ! -x "$runtime/venv/bin/python" ]]; then
  /opt/homebrew/bin/uv venv --python 3.11 "$runtime/venv"
fi
/opt/homebrew/bin/uv pip install --python "$runtime/venv/bin/python" \
  'pydantic==2.14.1' 'jsonschema==4.26.0' 'Pillow==13.0.0'

cd "$runtime/actions-runner"
if [[ ! -f .runner ]]; then
  work=$(mktemp -d /private/tmp/ama-runner-install.XXXXXX)
  trap 'rm -rf "$work"' EXIT
  curl --fail --location --retry 0 "$runner_url" --output "$work/runner.tar.gz"
  [[ $(shasum -a 256 "$work/runner.tar.gz" | awk '{print $1}') == "$runner_sha" ]] || { echo 'Runner checksum mismatch.' >&2; exit 2; }
  tar -xzf "$work/runner.tar.gz" -C "$runtime/actions-runner"
  # config.sh reads this environment variable; never expose a token in argv.
  ACTIONS_RUNNER_INPUT_TOKEN=$(gh api --method POST "repos/$repo/actions/runners/registration-token" --jq .token)
  export ACTIONS_RUNNER_INPUT_TOKEN
  ./config.sh --unattended --url "https://github.com/$repo" --name ama-mini \
    --labels ama-mini --work "$runtime/work"
  unset ACTIONS_RUNNER_INPUT_TOKEN
fi
echo 'Runner registered under leahai. No listener has been started.'
echo 'Install reviewed /usr/local/etc/ama configuration and launchd service before enabling jobs.'
echo 'Only the root-owned configuration installation requires administrator authentication.'
echo 'Official runner automatic updates remain enabled.'
