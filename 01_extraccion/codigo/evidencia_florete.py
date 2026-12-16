"""Evidencia temporal del movimiento de las dos personas. Sin nombres, marcador ni etiquetas."""
from __future__ import annotations

import csv

import numpy as np

from etiquetador import CADERAS, HOMBROS, MANOS_RAIZ, RODILLAS, TOBILLOS

PASOS = 50
HZ = 25
VENTANA_S = 0.5
MAX_DESFASE_S = 0.30
CANALES = ("tronco_x", "tronco_y", "manos_x", "manos_y", "rodillas", "pies",
           "separacion", "manos_observadas", "observado")
SIGNO = np.array([1, -1], dtype=np.float32)


def luces(filas, fps, total):
    """Las luces indican una ventana temporal. Una lectura ambigua exige revisión."""
    instantes = {}
    ambiguo = False
    validos = {("roja", "L"): "left", ("verde", "R"): "right"}
    for fila in filas:
        if all(fila.get(c) in ("", None) for c in ("canal", "lado", "cuadro_encendido", "t_encendido_s")):
            continue
        lado = validos.get((fila.get("canal"), fila.get("lado")))
        try:
            f = float(fila["cuadro_encendido"])
            t = float(fila["t_encendido_s"]) if fila.get("t_encendido_s") not in ("", None) else f / fps
        except (KeyError, ValueError, TypeError):
            ambiguo = True
            continue
        if (not lado or lado in instantes or isinstance(fila["cuadro_encendido"], bool)
                or not f.is_integer() or not 0 < f < total
                or not np.isfinite(t) or abs(t * fps - f) > 0.55
                or str(fila.get("discordante")).lower() not in ("false", "0")):
            ambiguo = True
            continue
        instantes[lado] = int(f)
    if not instantes or ambiguo:
        return ("ambiguas" if ambiguo else "sin_luces"), None, None
    ancla = min(instantes.values())
    if len(instantes) == 1:
        return next(iter(instantes)), ancla, None
    dt = (instantes["right"] - instantes["left"]) / fps
    if abs(dt) > MAX_DESFASE_S:
        return "ambiguas", None, None
    return "dos", ancla, dt


def secuencia(kp, sc, origen, mask, alto, fps, ancla):
    """Ventana de 2 s hasta el cuadro previo a la luz. El último canal es la máscara."""
    salida = np.zeros((2, PASOS, len(CANALES)), np.float32)
    if ancla is None:
        return salida
    indices = ancla - np.maximum(1, np.rint(np.arange(PASOS, 0, -1) * fps / HZ).astype(int))
    k = np.maximum(indices, 0)
    observado = (indices >= 0)[:, None] & mask[k, None] & np.isin(origen[k], (0, 3))

    def puntos(par):
        p = kp[k][:, :, par, :]
        confianza = sc[k][:, :, par]
        observado[:] &= np.all((confianza >= 0.3) & np.isfinite(p).all(axis=-1), axis=-1)
        return p

    hombros = puntos(HOMBROS).mean(axis=2)
    caderas = puntos(CADERAS).mean(axis=2)
    tobillos = puntos(TOBILLOS)
    rodillas = puntos(RODILLAS)
    observado &= np.isfinite(alto[k]) & (alto[k] > 1)
    # La oclusión de una mano no invalida las piernas y el tronco. Los dos
    # canales de manos solo se interpretan junto a su propia máscara.
    manos = kp[k][:, :, MANOS_RAIZ, :]
    confianza = sc[k][:, :, MANOS_RAIZ]
    manos_ok = observado & np.all((confianza >= 0.3) & np.isfinite(manos).all(-1), axis=-1)
    h = np.where(observado, alto[k], 1)
    # Ambas ranuras tienen el eje horizontal orientado hacia el centro del plano.
    salida[:, :, 0] = (SIGNO * (hombros[..., 0] - caderas[..., 0]) / h).T
    salida[:, :, 1] = ((caderas[..., 1] - hombros[..., 1]) / h).T
    hacia = SIGNO[None, :, None] * (manos[..., 0] - hombros[..., None, 0])
    salida[:, :, 2] = np.where(manos_ok, hacia.max(axis=-1) / h, 0).T
    salida[:, :, 3] = np.where(manos_ok, (manos[..., 1].mean(axis=2) - hombros[..., 1]) / h, 0).T
    salida[:, :, 4] = (np.ptp(rodillas[..., 0], axis=2) / h).T
    salida[:, :, 5] = (np.ptp(tobillos[..., 0], axis=2) / h).T
    ambos = observado.all(axis=1)
    separacion = np.abs(caderas[:, 1, 0] - caderas[:, 0, 0]) / h.mean(axis=1)
    salida[:, :, 6] = np.where(ambos, separacion, 0)
    salida[:, :, -2] = manos_ok.T
    salida[:, :, -1] = observado.T
    salida[~observado.T] = 0
    return salida


def plano_previo(video, fps, ancla):
    """Último plano de la ventana temporal, incluida la referencia de las luces."""
    import cv2
    from luces_v2.video import detect_cuts

    if ancla is None:
        return None, None
    inicio = max(0, ancla - round(PASOS * fps / HZ))
    cap = cv2.VideoCapture(str(video))
    cuadros = []
    try:
        if inicio and not cap.set(cv2.CAP_PROP_POS_FRAMES, inicio):
            raise OSError("No se pudo situar el vídeo en la ventana previa")
        for _ in range(inicio, ancla + 1):
            ok, frame = cap.read()
            if not ok:
                raise OSError("Vídeo incompleto en la ventana previa")
            cuadros.append(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    cuadros = np.asarray(cuadros)
    cortes = detect_cuts(cuadros)
    ultimo = int(cortes[-1]) if len(cortes) else 0
    return inicio + ultimo, cuadros[ultimo:]


def velocidades(cuadros, cajas, observado, fps, ancla):
    """Centro de caja compensado por paneo en el último medio segundo, en anchos/s."""
    from luces_v2.video import estimate_pan

    n = round(VENTANA_S * fps)
    if ancla is None or n < 2 or len(cuadros) <= n:
        return None
    inicio = ancla - n
    if not observado[[inicio, ancla]].all() or observado[inicio:ancla + 1].mean(axis=0).min() < 0.8:
        return None
    x = cajas[[inicio, ancla]][..., [0, 2]].mean(axis=-1)
    if not np.isfinite(x).all() or (x[:, 0] >= x[:, 1]).any():
        return None
    pan = estimate_pan(cuadros[-n-1:], scale=1.0)
    return SIGNO * (x[1] - x[0] + pan[-1] / 480) * fps / (ancla - inicio)


def ventana(v, desfase_s):
    """La última columna describe el desfase desde el punto de vista de cada lado."""
    if v is None:
        return np.zeros((2, 2), np.float32)
    dt = 0 if desfase_s is None else desfase_s
    return np.column_stack([v, SIGNO * dt]).astype(np.float32) / 0.2


def extraer(video, poses, luces_csv, salida):
    with luces_csv.open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    with np.load(poses, allow_pickle=False) as z:
        fps, total = float(z["fps"]), int(z["T"])
        lectura, ancla, desfase = luces(filas, fps, total)
        desde, cuadros = plano_previo(video, fps, ancla)
        mask, origen, cajas = z["mask"].astype(bool), z["origen"], z["B"]
        if desde is not None:
            if "cortes" in z:
                cortes = np.flatnonzero(z["cortes"][desde:ancla + 1])
                if len(cortes):
                    desde += int(cortes[-1])
                    cuadros = cuadros[int(cortes[-1]):]
            mask[:desde] = False
        origen[(~z["pres"].astype(bool)) & np.isin(origen, (0, 3))] = -1
        alto = (cajas[..., 3] - cajas[..., 1]) * int(z["H"])
        serie = secuencia(z["KP"], z["SC"], origen, mask, alto, fps, ancla)
    observado = mask[:, None] & np.isin(origen, (0, 3))
    v = velocidades(cuadros, cajas, observado, fps, ancla)
    with salida.open("wb") as f:
        np.savez_compressed(f, serie=serie, ventana=ventana(v, desfase), hay_velocidad=v is not None,
                            lectura=lectura, ancla=-1 if ancla is None else ancla, fps=fps,
                            desde=-1 if desde is None else desde)


def cargar(p):
    with np.load(p, allow_pickle=False) as z:
        serie = z["serie"]
        v = z["ventana"]
        ancla = int(z["ancla"])
        lectura = str(z["lectura"])
        if (serie.shape != (2, PASOS, len(CANALES)) or v.shape != (2, 2)
                or lectura not in ("sin_luces", "ambiguas", "left", "right", "dos")
                or (lectura in ("left", "right", "dos")) != (ancla > 0)
                or not np.isin(serie[..., -2:], (0, 1)).all()
                or np.any(serie[..., -2] > serie[..., -1])
                or np.any(serie[serie[..., -1] == 0] != 0)
                or np.any(serie[..., 2:4][serie[..., -2] == 0] != 0)):
            raise ValueError(f"Formato temporal incompatible en {p.name}")
        ambos = serie[..., -1].min(axis=0)
        cobertura = ambos.mean()
        reciente = ambos[-12:].mean()
        return {"serie": serie, "ventana": v, "lectura": lectura,
                "ancla": ancla if ancla >= 0 else None, "cobertura": float(cobertura),
                "cobertura_manos": float(serie[..., -2].min(axis=0).mean()),
                "apta_ventana": bool(z["hay_velocidad"]) and bool(np.isfinite(v).all()),
                "apta_serie": bool(cobertura >= 0.5 and reciente >= 0.75 and np.isfinite(serie).all())}
