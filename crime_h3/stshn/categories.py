"""Channel mapping for ST-SHN: exact `modalidad_hecho` string (SIDPOL, first composition) → channel.

Plan §3.2: 5 channels by modalidad_hecho; everything not named here goes to `otros`.
Exact strings were taken from data/lima/silver/delitos (2026-01..10); counts match plan §3.2:
HURTO + HURTO AGRAVADO = 47 714, ROBO + ROBO AGRAVADO = 17 168, HURTO DE VEHICULO = 8 160,
ESTAFA + EXTORSION = 17 712, remainder ≈ 17.4 k → otros.
Note: HURTO DE CELULAR / HURTO DE USO / ROBO DE CELULAR etc. deliberately fall to `otros`
(prefix matching would break the plan's channel volumes).
"""
from __future__ import annotations

CHANNELS = ["hurto", "robo", "vehiculo", "estafa_extorsion", "otros"]

MODALIDAD_TO_CHANNEL = {
    "HURTO": "hurto",
    "HURTO AGRAVADO": "hurto",
    "ROBO": "robo",
    "ROBO AGRAVADO": "robo",
    "HURTO DE VEHICULO": "vehiculo",
    "ESTAFA": "estafa_extorsion",
    "EXTORSION": "estafa_extorsion",
}


def channel(modalidad: str | None) -> str:
    """Channel of an event; unnamed modalities (and nulls) go to `otros`."""
    return MODALIDAD_TO_CHANNEL.get(modalidad or "", "otros")
