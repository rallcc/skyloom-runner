# Skyloom Colab Runner

Minimal runner repository for executing Skyloom Blender render jobs on Google Colab via GitHub Actions.

Contains no web app source code, credentials, client files, or render outputs. All sensitive runtime data is stored in GitHub Secrets and streamed privately to your Skyloom Cloudflare Worker dashboard.

## Required GitHub Secrets

- `SKYLOOM_URL` — Your deployed Skyloom Worker URL
- `WORKER_API_KEY` — Matching worker bearer token configured on Cloudflare
- `GOOGLE_ADC_JSON` — Google Application Default Credentials JSON (`application_default_credentials.json`)
