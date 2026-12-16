"""SCOUTING V2: la posicion de los dos tiradores en metros de pista, CUADRO A CUADRO, con la homografia
por cuadro de la etapa 11 (`pista_h_<clip>.npz`, que escribe `zona_tocado.guarda_h`).

POR QUE EXISTE (2026-10-14, `04_documentacion/informes/SCOUTING_V2_2026-10-14.md`). La etapa 7
(`grafica_pista`) solo tiene homografia en ~52 % de los anotados, y su x no es una posicion en la pista:
va relativa a un ancla porque no sabe donde esta el centro, y la zona del tocado sacada de ella acierta
0,346 (absoluta 0,283), menos que contestar siempre `middle` (0,399), en 1.255 anotados de florete. La
etapa 11 calibra la pista en cada cuadro con las rayas (`pista_lineas.calibrate`) y acierta 0,495. Sus
desplazamientos y los de la 7 si cuadran (mismo sentido 85-93 %). Esto saca de la 11 la serie entera.

QUE HACE, por clip:
  1. proyecta el punto de apoyo de cada tirador (`pies`, en pixeles, el de `zona_tocado.apoyo`) con la
     homografia de su cuadro, si la hay con confianza >= `min_conf`;
  2. tira lo imposible, y dice por que: fuera de la pista (`X_RECHAZO`, `Y_RECHAZO`), salto contra la
     mediana movil (`DESV_MAX_M`), velocidad imposible entre cuadros (`V_MAX`), y los dos tiradores
     cruzados mas de `CRUCE_M` (en florete no se adelantan: es la identidad o la homografia);
  3. rellena los huecos cortos (<= `HUECO_MAX_S`) por interpolacion lineal y los marca (`estado` 1);
  4. suaviza para la velocidad (media movil de `SUAVE_S`, solo dentro de tramos sin hueco).

NO toca la etapa 7 ni la 11: lee `pista_h_` y `poses_` y escribe `scout_<clip>.npz` (atomico). Sin
`pista_h_` (clip sin luz, o la 11 no llego a calibrar) devuelve None.

    python scouting_v2.py CLIP [CLIP ...]        escribe scout_ en TRABAJO y saca el resumen
    python scouting_v2.py --conjunto LISTA [--procesos 4]
                                                 todos los de la lista con `pista_h_` y `poses_`, en
                                                 paralelo y reanudable: salta los que ya tienen un
                                                 `scout_` mas nuevo que su `pista_h_`. Es la fase
                                                 `scouting_v2` del director (la ultima, 15/10).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

import rutas as RU

X_PISTA = 7.5
"""Media pista (las lineas de fondo a +-7 m) mas medio metro de holgura: lo que se mide contra la fisica."""
X_RECHAZO = 9.0
"""Fuera de +-9 m no hay pista (14 m + 1,5-2 m de salida por cada lado): ahi la homografia esta mal."""
Y_RECHAZO = 2.0
"""La pista tiene 1,5-2 m de ancho centrados en y = 0: mas de 2 m a un lado no es estar sobre ella."""
VENT_MED_S = 0.3
DESV_MAX_M = 0.6
"""Un punto a mas de 0,6 m de la mediana de sus 0,3 s es un salto de la homografia de ese cuadro, no un
movimiento: en 0,15 s ni una flecha (~5-6 m/s) recorre eso respecto a su propia mediana."""
V_MAX = 8.0
"""m/s entre dos cuadros medidos seguidos. La flecha llega a ~5-6 m/s; por encima de 8 es un salto."""
VELOCIDAD_SIMULTANEA = os.environ.get("FENCINGLY_SCOUT_VELOCIDAD") == "simultanea"
"""La campaña usa simultanea para evaluar todos los saltos con las posiciones de partida.
El director histórico conserva el orden original para reproducir sus informes."""
CRUCE_M = 0.5
"""El de la derecha mas de medio metro a la izquierda del de la izquierda: identidad o homografia mal."""
HUECO_MAX_S = 0.5
SUAVE_S = 0.33
"""Media movil de 0,33 s para la velocidad. Medido en los 99 clips NO anotados de los ensayos (desarrollo,
fuera de la validacion): con 0,2 s, |v| <= 6 m/s en 99,0 % (p99 5,95); con 0,33, 99,3 % (p99 5,12); con 0,5,
99,6 % pero aplana el pico de un fondo (~0,3-0,5 s)."""

ESTADO_NADA, ESTADO_MEDIDO, ESTADO_INTERP = -1, 0, 1
MOTIVOS = ("sin_h", "sin_pies", "fuera", "salto", "velocidad", "cruce")


def homografias_validas(H, conf, min_conf):
    """Una confianza alta requiere también una homografía finita e invertible."""
    H = np.asarray(H, np.float64)
    validas = np.isfinite(H).all(axis=(1, 2)) & np.isfinite(conf) & (conf >= min_conf)
    validas[validas] = np.linalg.matrix_rank(H[validas]) == 3
    return validas


def _proyecta(H, conf, pies, min_conf):
    """QUE DEVUELVE: xy (T, 2, 2) en metros y motivo (T, 2) de cada hueco (indice en MOTIVOS, -1 si hay)."""
    import pista_lineas as PL
    T = len(H)
    xy = np.full((T, 2, 2), np.nan, np.float64)
    mot = np.full((T, 2), MOTIVOS.index("sin_h"), np.int8)
    H = np.asarray(H, np.float64)
    hok = homografias_validas(H, conf, min_conf)

    # perspectiveTransform devuelve (0, 0) si |w| <= FLT_EPSILON. Comprobar el
    # denominador con los mismos puntos float32 que to_m: el centro real sí es válido.
    with np.errstate(invalid="ignore", over="ignore"):
        p = np.asarray(pies, np.float32)
        w = H[:, 2, 0, None] * p[..., 0] + H[:, 2, 1, None] * p[..., 1] + H[:, 2, 2, None]
    tiene_pie = np.isfinite(p).all(axis=2)
    mot[hok[:, None] & ~tiene_pie] = MOTIVOS.index("sin_pies")
    ok = hok[:, None] & tiene_pie & np.isfinite(w) & (np.abs(w) > np.finfo(np.float32).eps)
    for t in np.flatnonzero(ok.any(axis=1)):
        xy[t] = PL.to_m(H[t], p[t])
    ok &= np.isfinite(xy).all(axis=2)
    xy[~ok] = np.nan
    mot[ok] = -1
    return xy, mot


def _mediana_movil(x, w):
    """Mediana finita de cada ventana centrada, NaN donde hay menos de 3 datos."""
    out = np.full(len(x), np.nan)
    if len(x) < 3:
        return out
    h = min(w // 2, len(x))
    x = np.where(np.isfinite(x), x, np.nan)
    v = np.lib.stride_tricks.sliding_window_view(np.pad(x, h, constant_values=np.nan), 2 * h + 1)
    # Ordenar las ventanas de una vez. Los NaN quedan al final, incluidos los del borde.
    n = np.isfinite(v).sum(axis=1)
    i = np.flatnonzero(n >= 3)
    s = np.sort(v, axis=1)
    out[i] = (s[i, (n[i] - 1) // 2] + s[i, n[i] // 2]) * 0.5
    return out


def _limpia(xy, mot, fps):
    """Tira lo imposible (marca el motivo) y devuelve xy limpio."""
    xy = xy.copy()
    fuera = (np.abs(xy[..., 0]) > X_RECHAZO) | (np.abs(xy[..., 1]) > Y_RECHAZO)
    mot[fuera] = MOTIVOS.index("fuera")
    xy[fuera] = np.nan
    w = max(3, int(round(VENT_MED_S * fps)) | 1)
    for s in (0, 1):
        med = _mediana_movil(xy[:, s, 0], w)
        salto = np.isfinite(xy[:, s, 0]) & np.isfinite(med) & (np.abs(xy[:, s, 0] - med) > DESV_MAX_M)
        mot[salto, s] = MOTIVOS.index("salto")
        xy[salto, s] = np.nan
        for _ in range(3):
            idx = np.flatnonzero(np.isfinite(xy[:, s, 0]))
            if len(idx) < 2:
                break
            v = np.abs(np.diff(xy[idx, s, 0])) * fps / np.diff(idx)
            malos = np.flatnonzero(v > V_MAX)
            if not len(malos):
                break
            # Dos velocidades excesivas pueden compartir un único punto malo. En la versión
            # histórica, si se borra al llegar a él, al salir de él se compara NaN con db y
            # también se borra el siguiente. La copia aísla las decisiones de esta pasada.
            x = xy[:, s, 0]
            if VELOCIDAD_SIMULTANEA:
                x = x.copy()
            med = _mediana_movil(x, w)
            for m in malos:
                a, b = idx[m], idx[m + 1]
                da = abs(x[a] - med[a]) if np.isfinite(med[a]) else 0.0
                db = abs(x[b] - med[b]) if np.isfinite(med[b]) else 0.0
                q = a if da > db else b
                mot[q, s] = MOTIVOS.index("velocidad")
                xy[q, s] = np.nan
    ambos = np.isfinite(xy[:, 0, 0]) & np.isfinite(xy[:, 1, 0])
    cruce = ambos & (xy[:, 1, 0] - xy[:, 0, 0] < -CRUCE_M)
    mot[cruce] = MOTIVOS.index("cruce")
    xy[cruce] = np.nan
    return xy, mot


def _rellena(xy, util, fps, cortes=None):
    """Interpola los huecos de hasta `HUECO_MAX_S` entre dos cuadros medidos, solo en cuadros utiles."""
    estado = np.where(np.isfinite(xy[..., 0]), ESTADO_MEDIDO, ESTADO_NADA).astype(np.int8)
    hmax = int(round(HUECO_MAX_S * fps))
    out = xy.copy()
    for s in (0, 1):
        idx = np.flatnonzero(estado[:, s] == ESTADO_MEDIDO)
        for a, b in zip(idx[:-1], idx[1:]):
            if cortes is not None and cortes[a + 1:b + 1].any():
                continue
            if 1 < b - a <= hmax + 1 and util[a:b + 1].all():
                f = (np.arange(a + 1, b) - a) / (b - a)
                out[a + 1:b, s] = xy[a, s] + f[:, None] * (xy[b, s] - xy[a, s])
                estado[a + 1:b, s] = ESTADO_INTERP
    return out, estado


def _suaviza(x, fps):
    """Media movil centrada de `SUAVE_S` dentro de cada tramo seguido con dato; NaN fuera."""
    k = max(1, int(round(SUAVE_S * fps)) | 1)
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    t = 0
    T = len(x)
    while t < T:
        if not ok[t]:
            t += 1
            continue
        u = t
        while u < T and ok[u]:
            u += 1
        seg = x[t:u]
        if len(seg) >= k:
            pad = np.pad(seg, k // 2, mode="edge")
            out[t:u] = np.convolve(pad, np.ones(k) / k, mode="valid")
        else:
            out[t:u] = seg
        t = u
    return out


def tramos(util, cortes):
    """Bloques contiguos con pareja y cámara compatibles."""
    if not len(util):
        return
    inicio = util & ~np.r_[False, util[:-1]]
    fin = util & ~np.r_[util[1:], False]
    if cortes is not None:
        inicio |= util & cortes
        fin[:-1] |= util[:-1] & cortes[1:]
    for a, b in zip(np.flatnonzero(inicio), np.flatnonzero(fin)):
        yield slice(a, b + 1)


def rellenos_sin_anclas(origen, util, cortes):
    """Descarta poses antiguas que usaron anclas de otro plano o tramo de seguimiento."""
    observado = np.isin(origen, (0, 3))
    sin_anclas = np.isin(origen, (1, 2))
    for tramo in tramos(util, cortes):
        antes = np.logical_or.accumulate(observado[tramo], axis=0)
        despues = np.logical_or.accumulate(observado[tramo][::-1], axis=0)[::-1]
        interpolado = origen[tramo] == 1
        sin_anclas[tramo] &= ~np.where(interpolado, antes & despues, antes | despues)
    return sin_anclas


def mediciones(H, conf, pies, min_conf, fps, util, cortes):
    xy, mot = _proyecta(H, conf, pies, min_conf)
    xy[~util] = np.nan
    for tramo in tramos(util, cortes):
        xy[tramo], mot[tramo] = _limpia(xy[tramo], mot[tramo], fps)
    return xy, mot


def posiciones(clip, trabajo=None):
    """QUE DEVUELVE: dict con la serie del clip, o None si no hay `pista_h_` (o no hay `poses_`)."""
    T_ = pathlib_(trabajo)
    ph, pp = T_ / ("pista_h_%s.npz" % clip), T_ / ("poses_%s.npz" % clip)
    if not (ph.is_file() and pp.is_file()):
        return None
    with np.load(ph, allow_pickle=False) as z:
        H, conf, pies = z["H"].astype(np.float64), z["conf"].astype(np.float64), z["pies"].astype(np.float64)
        if "apoyo_medido" in z:
            pies[~z["apoyo_medido"].astype(bool)] = np.nan
        cortes = z["cortes"].astype(bool) if "cortes" in z else None
        fps, tf, min_conf = float(z["fps"]), int(z["cuadro_tocado"]), float(z["min_conf"])
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
    with np.load(pp, allow_pickle=False) as z:
        mask = z["mask"].astype(bool)
        if "origen" in z:
            # Las cachés anteriores a apoyo_medido también indican las poses inventadas.
            medido = np.isin(z["origen"][:len(pies)], (0, 3))
            pies[:len(medido)][~medido] = np.nan
    T = len(H)
    util = np.zeros(T, bool)
    util[:min(T, len(mask))] = mask[:T]
    xy, mot = mediciones(H, conf, pies, min_conf, fps, util, cortes)
    xy, estado = _rellena(xy, util, fps, cortes)
    mot[estado >= 0] = -1
    xs = np.full((T, 2), np.nan)
    vel = np.full_like(xs, np.nan)
    for s in (0, 1):
        for tramo in tramos(estado[:, s] >= 0, cortes):
            xs[tramo, s] = _suaviza(xy[tramo, s, 0], fps)
            if tramo.stop - tramo.start >= 3:
                vel[tramo, s] = np.gradient(xs[tramo, s]) * fps
    return {"clip": clip, "x": xy[..., 0].astype(np.float32), "y": xy[..., 1].astype(np.float32),
            "x_suave": xs.astype(np.float32), "vel": vel.astype(np.float32), "estado": estado,
            "motivo": mot, "conf_h": conf.astype(np.float32), "util": util, "fps": fps,
            "cuadro_tocado": tf, "sep": (xy[:, 1, 0] - xy[:, 0, 0]).astype(np.float32)}


def pathlib_(trabajo):
    import pathlib
    return pathlib.Path(trabajo) if trabajo else RU.TRABAJO


def escribe(d, trabajo=None):
    """`scout_<clip>.npz`, atomico (.part + os.replace): un corte a mitad no deja un fichero roto."""
    p = pathlib_(trabajo) / ("scout_%s.npz" % d["clip"])
    tmp = p.with_name(p.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v))
                                   for k, v in d.items()}, motivos=np.array(MOTIVOS))
    os.replace(tmp, p)
    return p


def x_en(d, t, vent=0):
    """QUE DEVUELVE: la x media de los tiradores con dato en el cuadro t (o la mediana en t +- vent), o None."""
    a, b = max(0, t - vent), min(len(d["x"]), t + vent + 1)
    if a >= b:
        return None
    xs = np.where(d["estado"][a:b] >= 0, d["x"][a:b], np.nan)
    n = np.isfinite(xs).sum(1)
    m = np.nansum(xs, 1) / np.maximum(n, 1)
    m = m[n > 0]
    return float(np.median(m)) if len(m) else None


def resumen(d):
    """Una fila por clip: cobertura, rechazos por motivo, la x y la zona en el tocado, y la fisica."""
    import zona_tocado as ZT
    u = d["util"]
    nu = int(u.sum())
    e = d["estado"]
    ambos = (e[:, 0] >= 0) & (e[:, 1] >= 0)
    x = d["x"]
    ok = e >= 0
    r = {"clip": d["clip"], "T": len(x), "n_utiles": nu,
         "n_ambos_medidos": int(((e == ESTADO_MEDIDO).all(1) & u).sum()),
         "frac_ambos": round(float(ambos[u].mean()), 4) if nu else None,
         "frac_alguno": round(float((ok[:, 0] | ok[:, 1])[u].mean()), 4) if nu else None,
         "frac_interp": round(float((e == ESTADO_INTERP)[u].mean()), 4) if nu else None}
    for i, m in enumerate(MOTIVOS):
        r["n_" + m] = int(((d["motivo"] == i) & u[:, None]).sum())
    tf = d["cuadro_tocado"]
    for nom, v in (("x_tocado_m", 0), ("x_tocado_vent5_m", 5)):
        xt = x_en(d, tf, v) if 0 <= tf < len(x) else None
        r[nom] = None if xt is None else round(xt, 3)
    r["zona"] = ZT.ZONAS[ZT.zona(r["x_tocado_m"])] if r["x_tocado_m"] is not None else None
    r["zona_vent5"] = ZT.ZONAS[ZT.zona(r["x_tocado_vent5_m"])] if r["x_tocado_vent5_m"] is not None else None
    xv = x[ok]
    sep = d["sep"][ambos]
    v = np.abs(d["vel"][np.isfinite(d["vel"])])
    r.update(frac_x_en_pista=round(float((np.abs(xv) <= X_PISTA).mean()), 4) if len(xv) else None,
             frac_sep_ok=round(float(((sep >= 0.5) & (sep <= 14)).mean()), 4) if len(sep) else None,
             sep_p50=round(float(np.median(sep)), 3) if len(sep) else None,
             vel_p95=round(float(np.percentile(v, 95)), 3) if len(v) else None,
             frac_vel_ok=round(float((v <= 6.0).mean()), 4) if len(v) else None)
    return r


def corre(clip, trabajo=None):
    d = posiciones(clip, trabajo)
    if d is None:
        return {"clip": clip, "motivo": "sin pista_h_"}
    escribe(d, trabajo)
    r = resumen(d)
    r["motivo"] = "ok"
    return r


def pendientes(clips, trabajo=None):
    """Los clips con `pista_h_` y `poses_` cuyo `scout_` falta o es mas viejo que su `pista_h_` (si la etapa
    11 se rehace, el scout_ se rehace). Lee el directorio UNA vez: con ~100.000 clips, mirar fichero a
    fichero son minutos."""
    T_ = pathlib_(trabajo)
    fs = {e.name: e for e in os.scandir(T_)}
    out = []
    for c in clips:
        h, p, s = fs.get("pista_h_%s.npz" % c), fs.get("poses_%s.npz" % c), fs.get("scout_%s.npz" % c)
        if h is None or p is None:
            continue
        if s is None or s.stat().st_mtime < h.stat().st_mtime:
            out.append(c)
    return out


def _uno(c):
    try:
        return corre(c)
    except Exception as ex:
        return {"clip": c, "motivo": "FALLA %s: %s" % (type(ex).__name__, str(ex)[:120])}


def todos(clips, procesos=4, trabajo=None):
    """Corre `corre` en los pendientes con `procesos` procesos de CPU. Devuelve las cuentas."""
    T_ = pathlib_(trabajo)
    for e in os.scandir(T_):
        if e.name.startswith("scout_") and e.name.endswith(".npz.part"):
            os.remove(e.path)
            """Un `.part` es un `scout_` cortado a mitad (se paro el proceso): se tira y se rehace."""
    pend = pendientes(clips, trabajo)
    n = {"lista": len(clips), "pendientes": len(pend), "ok": 0, "fallas": 0}
    print("scouting_v2: %d clips en la lista, %d pendientes, con %d procesos" % (len(clips), len(pend), procesos),
          flush=True)
    if not pend:
        return n
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(procesos) as ex:
        for i, r in enumerate(ex.map(_uno, pend, chunksize=16), 1):
            if r.get("motivo") == "ok":
                n["ok"] += 1
            else:
                n["fallas"] += 1
                print("  %s %s" % (r["clip"], r["motivo"]), flush=True)
            if i % 2000 == 0:
                print("  %d de %d en %.0f s" % (i, len(pend), time.time() - t0), flush=True)
    n["s"] = round(time.time() - t0, 1)
    print("scouting_v2: %(ok)d escritos, %(fallas)d fallas, en %(s).0f s" % n, flush=True)
    return n


if __name__ == "__main__":
    if "--conjunto" in sys.argv:
        lista = sys.argv[sys.argv.index("--conjunto") + 1]
        npr = int(sys.argv[sys.argv.index("--procesos") + 1]) if "--procesos" in sys.argv else 4
        r = todos([l.strip() for l in open(lista, encoding="utf-8") if l.strip()], npr)
        sys.exit(1 if r["fallas"] > max(10, 0.01 * r["pendientes"]) else 0)
        """Un clip suelto que falla (un npz roto) se dice y no para la corrida; mas del 1 % es otra cosa."""
    for c in sys.argv[1:]:
        print(corre(c))
