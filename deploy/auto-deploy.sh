#!/usr/bin/env bash
# Pull-based deploy, run by a systemd timer on the VPS:
# redeploy when origin/main has a new commit and every GitHub Actions check on it passed.
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/civo/loan-app}
REPO=davudumon/loan-classification-prediction
HEALTH_URL=http://127.0.0.1:3500/

cd "$REPO_DIR"
git fetch -q origin main
current=$(git rev-parse HEAD)
target=$(git rev-parse origin/main)
[ "$current" = "$target" ] && exit 0

runs=$(curl -fsS -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/$REPO/commits/$target/check-runs")
total=$(jq '.total_count' <<<"$runs")
pending=$(jq '[.check_runs[] | select(.status != "completed")] | length' <<<"$runs")
failed=$(jq '[.check_runs[] | select(.conclusion != "success")] | length' <<<"$runs")

if [ "$total" -eq 0 ] || [ "$pending" -gt 0 ]; then
  echo "commit ${target:0:7}: CI belum selesai, cek lagi nanti"
  exit 0
fi
if [ "$failed" -gt 0 ]; then
  echo "commit ${target:0:7}: CI gagal, deploy dilewati"
  exit 0
fi

echo "commit ${target:0:7}: CI lulus, deploy dimulai"
git merge -q --ff-only origin/main
sudo docker compose up -d --build

for _ in $(seq 1 30); do
  if curl -fsS -o /dev/null "$HEALTH_URL"; then
    echo "commit ${target:0:7}: live di $HEALTH_URL"
    exit 0
  fi
  sleep 2
done

# the new build never answered: go back to the commit that was running before
echo "commit ${target:0:7}: health check gagal, rollback ke ${current:0:7}"
git reset -q --hard "$current"
sudo docker compose up -d --build
exit 1
