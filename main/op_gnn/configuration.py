"""Indlæsning af den fælles JSON-konfiguration for hele eksperimentet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# Saml alle relative data- og resultatstier under main/, så eksperimentet ikke
# opretter projektfiler uden for det tilladte arbejdsområde.
MAIN_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = Path(__file__).with_name("settings.json")


def load_settings(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Læs indstillingerne, så alle trin benytter den samme konfiguration."""
    # JSON-filen er den eneste kilde til valg af parametre gennem hele forløbet.
    return json.loads(Path(settings_path).read_text(encoding="utf-8"))


def configured_path(value: str | Path) -> Path:
    """Fortolk relative stier fra main-mappen, så resultater bliver i projektets scope."""
    # Absolutte stier bevares, mens relative stier forankres i main-mappen.
    path = Path(value)
    return path if path.is_absolute() else MAIN_DIRECTORY / path
