"""Comprobación de CPU sobre clips concretos, en lectura.

    python medir_seguimiento.py --trabajo DIRECTORIO CLIP [CLIP ...]

Usar una revisión del modo estándar. La simulación indica qué cajas y cuadros
revisar según SALTOS §4 (índices desde cero, extremos incluidos). La precisión
de identidad requiere ver esos cuadros. Scouting se mide sobre las poses y H
ya disponibles, por lo que para comparar variantes hay que generarlas por separado.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extrae_pareja as EP
import scouting_v2 as SV


def intervalos(mask):
    limites = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    limites[:, 1] -= 1
    return limites.tolist()


def simula_rival(ruta):
    if not ruta.is_file():
        return None
    with np.load(ruta, allow_pickle=False) as z:
        if "motivo" in z and "SALTO_PIE=rival" in str(z["motivo"]):
            return {"ya_aplicado": True}
        B, pres, mask = z["B"], z["pres"].astype(bool), z["mask"].astype(bool)
    fuera = EP.descartes_por_rival(B, pres, mask)
    nueva = pres & ~fuera
    util, _, _ = EP._recorta(nueva, mask)
    return {
        "cajas_quitadas": int(fuera.sum()),
        "izquierda": intervalos(fuera[:, 0]),
        "derecha": intervalos(fuera[:, 1]),
        "recorte": intervalos(mask & ~util),
        "utiles_antes": int(mask.sum()),
        "utiles_despues": int(util.sum()),
        "ambos_antes": int(pres[mask].all(axis=1).sum()),
        "ambos_despues": int(nueva[util].all(axis=1).sum()),
    }


def mide_scout(clip, trabajo):
    d = SV.posiciones(clip, trabajo)
    if d is None:
        return None
    r = SV.resumen(d)
    # Criterio B4 de la auditoría de scouting_v2. Solo pares medidos y consecutivos.
    medido = (d["estado"] == SV.ESTADO_MEDIDO) & d["util"][:, None]
    dx = np.abs(np.diff(d["x"], axis=0))[medido[:-1] & medido[1:]]
    r["velocidad_simultanea"] = SV.VELOCIDAD_SIMULTANEA
    r["n_medidos"] = int(medido.sum())
    r["n_interpolados"] = int((d["estado"] == SV.ESTADO_INTERP).sum())
    r["frac_dx_ok"] = float((dx <= 0.3).mean()) if dx.size else None
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trabajo", type=Path, required=True)
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()
    for clip in args.clips:
        resultado = {
            "clip": clip,
            "simulacion_rival": simula_rival(args.trabajo / f"revision_{clip}.npz"),
            "scout_actual": mide_scout(clip, args.trabajo),
        }
        print(json.dumps(resultado, allow_nan=False, ensure_ascii=False))
