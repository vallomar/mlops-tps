"""Contrôles de sécurité du dépôt : secrets et conteneur."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|-----BEGIN [A-Z ]*PRIVATE KEY)")


def fichiers():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    return [ROOT / f for f in out if f]


def test_env_jamais_versionne():
    assert not [f for f in fichiers() if f.name == ".env"]
    assert ".env" in (ROOT / ".gitignore").read_text().split()
    assert ".env" in (ROOT / ".dockerignore").read_text().split()


def test_aucun_secret_connu_dans_le_depot():
    texte = [f for f in fichiers() if f.suffix in {".py", ".yml", ".yaml", ".md", ".txt", ".json", ""} and f.is_file()]
    assert not [f for f in texte if SECRET.search(f.read_text(errors="ignore"))]


def test_conteneur_sans_root():
    lignes = (ROOT / "Dockerfile").read_text().splitlines()
    assert "USER appuser" in lignes and lignes.index("USER appuser") < next(i for i, l in enumerate(lignes) if l.startswith("CMD"))


def test_dependances_figees():
    for l in (ROOT / "requirements.txt").read_text().split():
        assert "==" in l, l
