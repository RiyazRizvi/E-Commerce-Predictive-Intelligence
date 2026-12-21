# Public deployment on Vercel Hobby (two NEW projects, free plan only)

**Status (2026-12-21): deployed and public.** Web: https://ecommerce-pi-web.vercel.app . API: https://ecommerce-pi-api.vercel.app .
Nothing here is committed to Git; the models and runtime snapshot are uploaded straight from staged directories.

## Architecture (what is actually running)

```
browser -> ecommerce-pi-web  (static React build, Vercel CDN, hash routes: /#/orders ...)
              | rewrites /api/*, /health, /ready, /docs, /openapi.json (server side, no CORS involved)
              v
           ecommerce-pi-api  (ONE Python 3.12 function `api/main.py`, FastAPI, snapshot mode)
              | reads at start-up, SHA-256-verified: models/*.joblib (+manifest) and runtime/ (25.8 MB snapshot)
```
* The API serves REAL model inference (same code, same models, same feature builder as the local project; parity is tested, below).
* Vercel quirk: a root `api/` directory is the functions directory for the Python runtime. Our `api/main.py` (exports `app`) therefore becomes the single function
  `api/main`, and `deploy/vercel/backend/vercel.json` rewrites `/(.*)` to `/api/main`. `RUNTIME_DIR` defaults to `<root>/runtime` automatically when the `VERCEL`
  environment variable is set and `runtime/manifest.json` exists (`api/config.py: _default_runtime_dir`); locally this never switches on by itself.
* Deployment projects: `ecommerce-pi-api` (backend) and `ecommerce-pi-web` (frontend), team "Mohammed Riyaz" (Hobby). The owner's existing portfolio project is untouched.

**Everything below targets the two NEW projects with explicit names. Never run `vercel link` / `vercel deploy` in the repository root or in the portfolio folder.**
Commands run inside `build/vercel-backend` or `build/vercel-frontend` (git-ignored staged directories).
Helper used in these notes: `v() { npx --yes vercel@latest "$@"; }` (zsh does not word-split a command stored in a variable).
`vercel link` writes `.env.local` (a short-lived OIDC token) into the directory: delete it after linking. Re-running `stage_vercel.py` wipes `.vercel/`, so link again.

## 0. Once: sign in and look around (read-only)
```bash
v login ; v whoami ; v teams ls          # the plan must be Hobby; decline any Pro trial or upgrade prompt, add no payment method
v project ls                             # the two new projects must not exist yet; never touch the portfolio project
v billing usage                          # shared monthly allowance (1M invocations, 4 h Active CPU, 360 GB-hrs, 100 GB transfer)
```

## 1. Build and verify locally (repeat if inputs change)
```bash
python -m src.deploy.snapshot build --out runtime        # hash-verified runtime snapshot (~26 MB)
python scripts/make_parity_reference.py                   # reference results from the ORIGINAL pipeline (build/validation/parity_reference.json)
python scripts/stage_vercel.py backend                    # build/vercel-backend (prints the manifest SHA-256; audits for csv/parquet/db/ipynb/env)
./scripts/validate_linux_bundle.sh                        # linux/amd64 install + size + parity + memory (Docker, emulated)
python -m pytest -q && (cd frontend && npm test)
```

## 2. Deploy the backend (project `ecommerce-pi-api`)
```bash
v project create ecommerce-pi-api --scope <team-slug>     # NOT "project add"
cd build/vercel-backend
v link --yes --project ecommerce-pi-api --scope <team-slug> ; rm -f .env.local
v env add RUNTIME_MANIFEST_SHA256 production --sensitive  # paste the manifest SHA-256 printed by stage_vercel.py (pins the snapshot)
v deploy --dry --format=json --scope <team-slug>          # file list: models/ and runtime/ present, no csv / parquet
# protect BEFORE the first public moment: the default ("all_except_custom_domains") leaves the production alias public
v project protection enable ecommerce-pi-api --vercel-authentication --deployment-type all --yes --scope <team-slug>
v deploy --prod --yes --scope <team-slug>
```
Protected deployments are reached by tests through the project's *Protection Bypass for Automation* secret (header `x-vercel-protection-bypass`,
`scripts/check_deployment.py --bypass-file <file holding the secret>`). Keep that secret out of chat, logs and Git.
```bash
python scripts/check_deployment.py https://ecommerce-pi-api.vercel.app --reference build/validation/parity_reference.json --bypass-file <secret file>
```
(17 live checks including prediction parity on Vercel's real platform. The app's own limiter allows ~60 weighted requests/min per client: wait about a minute between runs.)

## 3. WAF rate-limit rule (CLI works; Hobby allows ONE rate-limit rule per project, fixed window, counted per region)
```bash
cd build/vercel-backend    # (or build/vercel-frontend with --project ecommerce-pi-web and --condition value "/")
v firewall rules add rate-limit-api --project ecommerce-pi-api --scope <team-slug> --action rate_limit \
  --condition '{"type":"path","op":"pre","value":"/api"}' --rate-limit-requests 100 --rate-limit-window 60 \
  --rate-limit-algo fixed_window --rate-limit-keys ip --rate-limit-action rate_limit --yes     # stages a DRAFT
v firewall diff ... ; v firewall publish ... --confirm-name <project> --effects-digest <digest printed by the first publish attempt>   # needs a human "yes"
v firewall rules list --project <project> --scope <team-slug>
```
Live rules: `rate-limit-api` (path starts with `/api`) and `rate-limit-web` (path starts with `/`), both 100 requests / 60 s / IP, response 429.
**Not yet tested for enforcement** (see "Verified vs not verified" below). Emergency switch: Firewall -> Attack Challenge Mode (free on all plans).
App-level backstops: per-instance limiter (`api/protect.py`), batch cap 20, CDN `s-maxage=600` on read-only responses. CORS is not a security boundary.

## 4. Deploy the frontend (project `ecommerce-pi-web`)
```bash
python scripts/stage_vercel.py frontend --backend-host ecommerce-pi-api.vercel.app
v project create ecommerce-pi-web --scope <team-slug>
cd build/vercel-frontend
v link --yes --project ecommerce-pi-web --scope <team-slug> ; rm -f .env.local
v project protection enable ecommerce-pi-web --vercel-authentication --deployment-type all --yes --scope <team-slug>   # while testing
v deploy --prod --yes --scope <team-slug>
python scripts/check_deployment.py https://ecommerce-pi-web.vercel.app --reference build/validation/parity_reference.json --bypass-file <web secret file>
```
The proxy needs the backend reachable without a Vercel login, so the backend's protection was relaxed to `standard` (previews stay protected, the production alias is public)
only AFTER its WAF rule was live. Final public step (owner-approved):
```bash
v project protection disable ecommerce-pi-web --vercel-authentication --yes --scope <team-slug>
python scripts/check_deployment.py https://ecommerce-pi-web.vercel.app --reference build/validation/parity_reference.json     # no bypass: 17/17
```
The six pages use hash routes (`/#/orders`); a direct request to `/orders` returns 404 by design.

## 5. Free domain `<name>.is-a.dev`
1. In the web project: `v domains add <name>.is-a.dev ecommerce-pi-web` (or Settings -> Domains). Disable the "redirect to www" option. Vercel shows an **A record** value and a **TXT verification** value: use exactly what it shows (the is-a.dev guide's example A record is `216.198.79.1`).
2. Fork https://github.com/is-a-dev/register and add two files in `domains/`:
   `<name>.json`
   ```json
   { "owner": { "username": "RiyazRizvi" }, "records": { "A": ["<A value from Vercel>"] } }
   ```
   `_vercel.<name>.json`
   ```json
   { "owner": { "username": "RiyazRizvi" }, "records": { "TXT": "<TXT value from Vercel>" } }
   ```
3. Open the pull request with the template filled in (site link plus a screenshot, e.g. `docs/images/deployment/`). Review is by volunteers and can take a while; the `*.vercel.app` URL works meanwhile.
(Guide: https://docs.is-a.dev/guides/vercel/ . Official instructions win over this summary if they differ.)

## Rollback (NEW projects only)
```bash
v list ecommerce-pi-api --scope <team-slug>                 # deployments, newest first
v rollback <previous-deployment-url> --scope <team-slug>    # inside the project's staged dir
v rm <deployment-url> --scope <team-slug>                   # delete one bad deployment
v firewall rules ... / v firewall discard ...               # undo rule drafts; disable a rule if it blocks legitimate use
v project protection enable <project> --vercel-authentication --deployment-type all --yes --scope <team-slug>   # make a project private again at once
v project rm ecommerce-pi-web --scope <team-slug> ; v project rm ecommerce-pi-api --scope <team-slug>           # take the site down entirely
```
Remove the domain: delete `domains/<name>.json` and `domains/_vercel.<name>.json` from your fork of is-a-dev/register and open a PR. Hobby never charges
automatically; if a monthly allowance is exceeded the team is paused (visitors see 503) rather than billed.

## Measurements (2026-12-21)
| Item | Result | How measured |
|---|---|---|
| Bundle (Vercel build log) | 309.89 MB uncompressed (limit 500 MB Python); function about 85 MB compressed | `vercel deploy` build log / `vercel inspect` |
| Upload (staged backend) | 71 files, 26.6 MB (code, 4 model files, snapshot 25.8 MB) | `vercel deploy --dry` |
| Frontend | 0.3 MB staged; 708 KB built (`dist`) | `stage_vercel.py`, `npm run build` |
| Cold start (first request on a fresh deployment) | **15.3 s** (runtime dependency install 2.4 s, models 0.7 s, snapshot 7.5-8.1 s, rest = Python import / network) | timed `GET /ready` after `vercel deploy --prod`, region bom1 |
| Warm latency | about 0.33 s `/ready` direct; about 0.55 s through the web proxy; median predict 544-567 ms (round trip from India, includes network) | `check_deployment.py`, curl |
| Response sizes | largest 66.7 KB (monitoring report); 20-order batch 35 KB; all far below the 4.5 MB body limit | `check_deployment.py` |
| Function memory | **NOT measured on Vercel** (Hobby runtime logs do not report memory). Local linux/amd64 emulation: 468 MB after start, 722 MB peak after serving, limit 2 GB | Docker `validate_linux_bundle.sh`; read the real figure in the dashboard: project -> Observability |
| Account usage before deploy | 96 CDN requests / 1,000,000; <0.01 / 100 GB; 0 invocations; 0 / 360 GB-hrs; 0 / 4 h Active CPU | `vercel billing usage` |

## Verified vs not verified
Verified on the live deployment: 17/17 checks on the API (via bypass), 17/17 through the web proxy (via bypass), 17/17 through the public web URL with no bypass;
prediction parity (12 orders, features, scores and decisions identical to the original pipeline, max relative score difference 4.9e-16); six pages rendered with live data
and the four ML use cases exercised in a browser (see `docs/images/deployment/`); no MLflow / training / registration route exists; reserved test window refused (422); batch cap 20 (21 -> 413).
**Not verified:** (1) real cloud memory use; (2) enforcement of either WAF rate-limit rule (rules are published and listed as Enabled; no deliberate 100+ request burst was sent, so the 429 behaviour is
unconfirmed; the app limiter's 429 was observed, which is a different control); (3) cold-start variation across regions, idle times and traffic; (4) behaviour under real concurrent traffic;
(5) the is-a.dev domain (not requested yet).

## Data and licence
The dataset is CC BY-NC-SA 4.0 (Olist, via Kaggle). The deployment is a non-commercial demonstration with attribution in the footer and `NOTICE`. The snapshot is a derived
table kept OUT of Git and uploaded only to the new Vercel project. It contains no raw CSVs, customer ids, payments, review text or geolocation points.
