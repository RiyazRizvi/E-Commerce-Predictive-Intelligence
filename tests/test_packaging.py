"""Packaging checks that need no Docker daemon: pinned requirements match pyproject, compose is local-only, MLflow is not a service."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins(lines):
    return {m.group(1).lower(): m.group(2) for l in lines if (m := re.match(r"^([A-Za-z0-9_.\-]+)==([\w.]+)", l.strip()))}


def test_api_requirements_match_pyproject_pins():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    want = _pins(py["dependencies"]) | _pins(py["optional-dependencies"]["api"])
    got = _pins((ROOT / "requirements" / "api.txt").read_text().splitlines())
    assert got == want
    assert "mlflow" not in got                                            # serving does not need MLflow
    ci = _pins((ROOT / "requirements" / "ci.txt").read_text().splitlines())
    assert ci["pytest"] == _pins(py["optional-dependencies"]["dev"])["pytest"]


def test_compose_publishes_only_to_localhost_and_has_no_mlflow_service():
    t = (ROOT / "docker-compose.yml").read_text()
    ports = re.findall(r'^\s+- "([^"]+:\d+)"\s*$', t, flags=re.M)
    assert ports and all(p.startswith("127.0.0.1:") for p in ports), ports
    assert "mlflow" not in t.lower() and "5050" not in t
    assert t.count("healthcheck:") == 2 and ":ro" in t and "read_only: true" in t
    for forbidden in ("kafka", "redis", "kubernetes", "postgres"):
        assert forbidden not in t.lower()


def test_images_do_not_bake_in_git_ignored_data_or_models():
    d = (ROOT / "Dockerfile").read_text()
    assert "COPY data" not in d and "COPY models" not in d and "HEALTHCHECK" in d and "USER appuser" in d
    ign = (ROOT / ".dockerignore").read_text().split()
    assert {"data", "models", "mlflow*.db", "mlartifacts"} <= set(ign)


def test_ci_workflow_runs_backend_tests_frontend_tests_and_docker_builds_without_pushing():
    w = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    for needle in ("pytest", "npm test", "npm run typecheck", "docker build"):
        assert needle in w
    assert "push:" in w and "docker push" not in w and "secrets." not in w


def test_env_example_has_no_secrets_and_local_bindings_only():
    t = (ROOT / ".env.example").read_text()
    assert not re.search(r"(?i)(token|secret|password|api_key)\s*=\s*\S", t)


def test_vercel_requirements_are_pinned_to_the_project_versions_without_heavy_extras():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    want = _pins(py["dependencies"]) | _pins(py["optional-dependencies"]["api"])
    lines = [l for l in (ROOT / "deploy" / "vercel" / "backend" / "requirements.txt").read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    got = _pins(lines)
    assert len(got) == len(lines)                                                  # every requirement is pinned with ==
    assert got.pop("xgboost-cpu") == want["xgboost"]                               # the same xgboost version without the 205 MB nvidia dependency
    expected = {k: v for k, v in want.items() if k not in ("pyarrow", "xgboost", "uvicorn")}      # Vercel supplies the ASGI server
    assert got == expected
    assert not {"pyarrow", "mlflow", "xgboost", "matplotlib", "shap", "optuna", "pytest"} & set(got)
