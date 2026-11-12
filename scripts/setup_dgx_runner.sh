#!/bin/bash
# Run from a reviewed checkout as the existing rootless Docker user.
set -euo pipefail
umask 077

repo='Algnite-Solutions/aignite-medical-harness'
runtime='/home/aignitelab/ama-ci-runtime'
version='2.338.2'
checksum='670adb2f268fe21dcbb58b3db0e0aa9d5b3bddfe2c651481336e561ff86de945'

[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $EUID != 0 ]] || {
  echo 'Run as a non-root DGX Linux ARM64 user.' >&2; exit 2;
}
[[ $(id -un) == aignitelab ]] || { echo 'Run as aignitelab.' >&2; exit 2; }
export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
[[ -S /run/user/$(id -u)/docker.sock ]] || { echo 'Start rootless Docker first.' >&2; exit 2; }
docker info --format '{{json .SecurityOptions}}' | grep -q rootless
[[ $(gh api "repos/$repo" --jq .visibility) == private ]] || { echo 'Repository must be private.' >&2; exit 2; }
[[ ! -L $runtime && ! -L $runtime/actions-runner && ! -L $runtime/venv ]] || exit 2
mkdir -p "$runtime/actions-runner"
chmod 700 "$runtime" "$runtime/actions-runner"
case $(findmnt -n -o FSTYPE -T "$runtime") in
  nfs*|cifs|smb*) echo 'Place runtime and logs on local SSD.' >&2; exit 2 ;;
esac
if [[ ! -x "$runtime/venv/bin/python" ]]; then
  python3 -m venv "$runtime/venv"
fi
"$runtime/venv/bin/python" -m pip install '.[remote-tools]'

cd "$runtime/actions-runner"
if [[ ! -f .runner ]]; then
  staging=$(mktemp -d)
  trap 'rm -rf "$staging"' EXIT
  curl --fail --location --connect-timeout 15 --max-time 600 \
    "https://github.com/actions/runner/releases/download/v$version/actions-runner-linux-arm64-$version.tar.gz" \
    --output "$staging/runner.tar.gz"
  printf '%s  %s\n' "$checksum" "$staging/runner.tar.gz" | sha256sum --check -
  tar -xzf "$staging/runner.tar.gz" -C "$runtime/actions-runner"
  ACTIONS_RUNNER_INPUT_TOKEN=$(gh api --method POST "repos/$repo/actions/runners/registration-token" --jq .token)
  export ACTIONS_RUNNER_INPUT_TOKEN
  ./config.sh --unattended --url "https://github.com/$repo" --name ama-dgx \
    --labels ama-dgx --work "$runtime/work"
  unset ACTIONS_RUNNER_INPUT_TOKEN
fi
test -x externals/node24/bin/node
externals/node24/bin/node --version
echo 'DGX runner registered. Install /etc/ama/ci configuration before starting ama-ci.service.'
