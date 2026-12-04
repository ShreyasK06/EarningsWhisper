#!/usr/bin/env bash
# Deploy the backend to Google Cloud Run from the repo's Dockerfile.
#
#   gcloud auth login                       # once, in your browser
#   export PROJECT_ID=my-gcp-project        # billing must be enabled on it
#   export ANTHROPIC_API_KEY=...            # the key the hosted backend will spend
#   bash scripts/deploy_cloud_run.sh
#
# Optional: BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX adds a $5 budget alert.
# Upload excludes come from .gitignore (no .gcloudignore), so .venv, .env and
# data/raw stay local. Spend guards: max 2 instances, scale to zero, per-IP and
# daily rate limits in api/guards.py, and ANTHROPIC_BUDGET_USD in-process. Set a
# spend limit in the Anthropic Console too: the in-process cap resets on every
# cold start.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY}"
REGION="${REGION:-us-central1}"   # a free-tier region
SERVICE="${SERVICE:-earnings-whisper-api}"

cd "$(dirname "$0")/.."
gcloud config set project "$PROJECT_ID" >/dev/null

echo "Enabling APIs..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com

echo "Storing the API key in Secret Manager..."
if gcloud secrets describe ANTHROPIC_API_KEY >/dev/null 2>&1; then
  printf %s "$ANTHROPIC_API_KEY" | gcloud secrets versions add ANTHROPIC_API_KEY --data-file=- >/dev/null
else
  printf %s "$ANTHROPIC_API_KEY" | gcloud secrets create ANTHROPIC_API_KEY --data-file=- >/dev/null
fi
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
gcloud secrets add-iam-policy-binding ANTHROPIC_API_KEY \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role=roles/secretmanager.secretAccessor >/dev/null

echo "Building and deploying (first build takes several minutes)..."
gcloud run deploy "$SERVICE" --source . --region "$REGION" \
  --memory 2Gi --cpu 2 --execution-environment gen2 --cpu-boost --min-instances 0 --max-instances 2 --concurrency 4 --timeout 300 \
  --allow-unauthenticated \
  --set-env-vars "LLM_BACKEND=claude,CLAUDE_MODEL=claude-haiku-5-5,CLAUDE_EFFORT=low,ANTHROPIC_BUDGET_USD=3.0" \
  --set-secrets "ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest"

if [[ -n "${BILLING_ACCOUNT:-}" ]]; then
  gcloud billing budgets create --billing-account="$BILLING_ACCOUNT" \
    --display-name="earnings-whisper" --budget-amount=5USD \
    --threshold-rule=percent=0.5 --threshold-rule=percent=1.0 || echo "budget alert not created"
fi

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo "Deployed: $URL"
curl -s "$URL/tickers" | head -c 200; echo
