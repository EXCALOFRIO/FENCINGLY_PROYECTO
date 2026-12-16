"""ETAPA 11: DONDE fue el tocado, en metros de pista, en el cuadro en que se encienden las luces.

## POR QUE ESTO EXISTE

La posicion de la etapa 7 no dice nada de la zona del tocado. Medido el 2026-10-08 sobre lo ya
extraido, la x del final del clip contra `strip_location` (verdad humana):

    etapa 7, 2.145 clips      acierto 0,388   siempre `middle` 0,404   correlacion x-zona -0,003

Correlacion cero: el origen de `ancla_zonas` es una convencion en la mayoria de los clips, asi que
la x no sabe en que parte de la pista esta nadie. Esta etapa toma otra ruta:

    1  el CUADRO del tocado sale de las luces (`luces.py`, la etapa 9; se reutiliza su CSV)
    2  la homografia sale de las RAYAS PINTADAS identificadas por el patron del reglamento
       (`pista_lineas.py`) y se PROPAGA con el movimiento de camara medido hasta ese cuadro
    3  los pies son los de Sapiens 2 (`poses_<clip>.npz`), los mismos de todo el proyecto

## LO MEDIDO, con su denominador

El criterio se declaro ANTES de medir: entra si bate a `middle` con un intervalo del 95 % que no
cruce el cero **y** bate a la etapa 7 sobre los mismos clips. La cifra va en `CIFRA` y en
`pipeline.py --lista`; si no lo cumple, la etapa va APAGADA con ella al lado.

## LO QUE NO HACE

- **No contesta siempre.** Sin luz no hay cuadro de tocado, y sin homografia confiable en +-0,5 s
  del tocado no hay metros: en esos casos `motivo` dice cual de las dos falto y los metros van
  `None`, no cero.
- **No sustituye a la etapa 7** para los eventos: es solo el sitio del tocado.
"""
from __future__ import annotations

import csv
import os
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pista_lineas as PL  # noqa: E402
import rutas as RU  # noqa: E402

CFG_VIDEO = {"analysis_width": 640, "cut_threshold": 0.45}
CFG_PISTA = {"length_m": 14.0, "width_m": 1.5, "lines_m": [-7.0, -5.0, -2.0, 0.0, 2.0, 5.0, 7.0],
             "line_match_tol_m": 0.35, "min_conf": 0.35, "fencer_height_m": 1.65}
"""Los valores con los que se midio la cifra de abajo; cambiarlos obliga a volver a medir."""
VENTANA_S = 0.5
BANDA_ROTULO = 0.78
"""Fraccion de la altura a partir de la cual esta el rotulo del marcador: se excluye de las rayas."""
RESPALDO = os.environ.get("FENCINGLY_ZONA_RESPALDO", "0") == "1"
BANDA_RESPALDO = 0.84
"""EL RESPALDO DEL ROTULO (`ZONA_COBERTURA_2026-10-09.md`, candidata N). Medido el 2026-10-09: de los
clips que no contestan por "sin homografia confiable", casi la mitad no ve NUNCA dos rayas
transversales en un mismo cuadro, y a ojo la causa es que `observe` no encuentra el borde CERCANO de
la pista: queda justo debajo de `BANDA_ROTULO` o tapado por el rotulo FIE, que empieza hacia 0,84 de
la altura. Sin los dos bordes no se buscan rayas, aunque se vean. El respaldo SOLO actua donde la
regla de siempre no contesta: rehace los rasgos con la franja en `BANDA_RESPALDO` y aplica la misma
regla (calibracion hasta el tocado + 3, confianza >= 0,35, +-0,5 s). Un clip que ya contestaba sale
identico por construccion. La salida lo dice en `via_h` (`estricta` / `rotulo_<b>`). La cifra y la
decision (que es la que pone el defecto de arriba) estan en el informe."""
TRIPODE = os.environ.get("FENCINGLY_CAMARA_TRIPODE", "0") == "1"
TRIPODE_REGLA = (10, 3, True, True)
"""EL RESPALDO DE LA CAMARA DE TRIPODE (`CAMARA_TRIPODE_2026-10-09.md`, `pista_tripode.py`). Solo
actua donde la regla de siempre (y el respaldo del rotulo, si esta encendido) no contesta: ajusta una
camara fisica (pan, tilt, roll pequenio, zoom; pies sobre la linea central, estatura ~1,65 m) contra
las aristas ORIENTADAS de los 2 s antes del tocado, encadenados con el movimiento de camara, y acepta
con la regla `TRIPODE_REGLA` = (margen minimo, rayas minimas, tres seguidas, plausible) elegida en
AJUSTE. La salida lo dice en `via_h = tripode` y `metodo_h = tripode`. La cifra y la decision (que es
la que pone el defecto de arriba) estan en el informe."""
TRIPODE_VENT_S = 2.0
CIFRA = ("Zona ADOPTADA (2026-10-08, 1.313 clips anotados con respuesta): acierto 0,476 contra 0,353 "
         "de `middle`, +0,123 IC95 [+0,090, +0,155]; contra la etapa 7 en los mismos 694 clips 0,484 "
         "contra 0,343, +0,141 IC95 [+0,094, +0,187]. Correlacion x-zona 0,292 (etapa 7: -0,034). "
         "Cobertura 0,549. Por `via` de la luz: roi_sede +0,158, general_tras_roi +0,114, general "
         "+0,091, las tres con IC95 por encima de cero. Con rayas vistas (`metodo_h=lines`) 0,520.")
"""LA CIFRA, con el criterio que se declaro antes de medir. HISTORIA: con 582 clips (220 con respuesta)
la zona se quedo en +0,073 IC95 [-0,005, +0,150] y NO se adopto; el criterio no se toco, y con
1.313 clips pasa sus dos mitades con holgura. `x_tocado_m` es dato medido desde el primer dia. El paso siguiente declarado: pasar `x_tocado_m` al etiquetador
en lugar de la x de la etapa 7 y medir su cabeza `strip_location` (hoy 0,463 contra 0,397)."""

COLUMNAS = ["clip", "motivo", "cuadro_tocado", "via_luz", "cuadro_usado", "x_izq_m", "x_der_m",
            "x_tocado_m", "zona", "conf_h", "metodo_h", "frac_cuadros_con_h", "s", "via_h"]
FUSION = os.environ.get("FENCINGLY_ZONA_FUSION", "1") == "1"
"""LA ZONA FINAL, desempatada con el angulo del borde lejano (`ANGULO_FUSION_2026-10-09.md`, regla
D(2), ADOPTADA: acierto TOTAL de zona en PRUEBA 0,3089 -> 0,3338, +0,0249 IC97,5 por clip [+0,0113,
+0,0380], n = 2.130). El modelo del angulo es POR TORNEO, asi que aqui solo se miden los rasgos
(`angulo_lejano.rasgos`, ~0,4 s) y la zona final queda `pendiente_torneo` hasta que corra
`01_extraccion/zona_fusion.py` sobre el conjunto. `=0` no mide nada y deja las columnas vacias."""
COLUMNAS += ["ang_lejano", "desp_pies_m", "dos_pies", "x_angulo_m", "x_final_m", "zona_final", "via_zona"]
GUARDA_H = os.environ.get("FENCINGLY_GUARDA_H", "1") == "1"
"""LA HOMOGRAFIA DE CADA CUADRO (2026-10-13, para la corrida de florete; ENCENDIDA por defecto porque
lo decidio el usuario ese dia). Esta etapa ya calcula una homografia y su confianza en cada cuadro hasta el tocado + 3,
pero solo guardaba la x del cuadro usado. Con `=1` guarda tambien `pista_h_<clip>.npz` (H, conf,
metodo, pies en pixeles, largo del cuerpo): ~10-20 KB por clip y ningun calculo nuevo. Sirve para
lo que no se puede hacer sin volver a leer los videos: la posicion en metros de los dos tiradores
cuadro a cuadro y el registro entre clips del mismo torneo con acuerdo de referencias
(`REGISTRO_TORNEO_2026-10-09.md`). No cambia ninguna columna de `zona_<clip>.csv`."""

ZONAS = ["fotl_warning_box", "fotl_half", "middle", "fotr_half", "fotr_warning_box"]

# Sapiens 2 (308) -> el orden Halpe26 que esperan la mascara y el apoyo de `pista_lineas`.
# Indices de Sapiens MEDIDOS en este proyecto (ver DATOS_POR_CLIP.md): 5-6 hombros, 7-8 codos,
# 9-10 caderas, 11-12 rodillas, 13-14 tobillos, 15-17 / 18-20 dedo gordo, dedo pequenio, talon,
# 21 y 42 las raices de las manos (no hay munieca: la raiz ES la munieca).
_MAPA = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 21, 10: 42, 11: 9, 12: 10,
         13: 11, 14: 12, 15: 13, 16: 14, 20: 15, 21: 18, 22: 16, 23: 19, 24: 17, 25: 20}
_PIE = {0: [24, 20, 22], 1: [25, 21, 23]}
_TOBILLO = {0: 15, 1: 16}


def a_halpe(KP, SC):
    out = np.zeros(KP.shape[:2] + (26, 3), np.float32)
    for h, s in _MAPA.items():
        out[..., h, :2] = KP[..., s, :]
        out[..., h, 2] = SC[..., s]
    return out


def apoyos_pies(k, thr=0.3):
    """Misma referencia para centro y separación. Cada pie puede faltar independientemente."""
    pts = np.full((2, 2), np.nan, np.float32)
    for lado in (0, 1):
        idx = _PIE[lado]
        bien = (k[idx, 2] > thr) & np.isfinite(k[idx, :2]).all(axis=1)
        if bien.sum() >= 2:
            pts[lado] = k[idx][bien, :2].mean(0)
        elif k[_TOBILLO[lado], 2] > thr and np.isfinite(k[_TOBILLO[lado], :2]).all():
            pts[lado] = k[_TOBILLO[lado], :2]
    return pts


def apoyo(k, caja=None, thr=0.3):
    """Centro de los pies disponibles, con respaldo opcional de la base de la caja."""
    pts = apoyos_pies(k, thr)
    validos = np.isfinite(pts).all(axis=1)
    if validos.any():
        return pts[validos].mean(axis=0)
    if caja is None:
        return np.full(2, np.nan, np.float32)
    return np.array([(caja[0] + caja[2]) / 2, caja[3]], np.float32)


def largo_cuerpo(k, thr=0.3):
    """Tobillo-rodilla-cadera + cadera-hombro + hombro-nariz, en px (~0,93 x estatura)."""
    def seg(a, b):
        return np.linalg.norm(k[a, :2] - k[b, :2]) if k[a, 2] > thr and k[b, 2] > thr else np.nan
    piernas = np.array([seg(15, 13) + seg(13, 11), seg(16, 14) + seg(14, 12)])
    if not np.isfinite(piernas).any():
        return np.nan
    pierna = np.nanmean(piernas)
    if min(k[[5, 6, 11, 12], 2]) <= thr or not np.isfinite(pierna):
        return np.nan
    cad, hom = (k[11, :2] + k[12, :2]) / 2, (k[5, :2] + k[6, :2]) / 2
    tronco = np.linalg.norm(hom - cad)
    cuello = np.linalg.norm(k[0, :2] - hom) if k[0, 2] > thr else 0.18 * (pierna + tronco)
    return float(pierna + tronco + cuello)


def zona(x, m=2.0):
    """La misma particion que `verifica_ancla_v2.zona`: +-2 m puesta en guardia, +-5 m aviso."""
    return 0 if x < -5 else 4 if x > 5 else 1 if x < -m else 3 if x > m else 2


def cuadro_tocado(clip, video, torneo):
    """QUE DEVUELVE: (cuadro, via). Reutiliza `lights_<clip>.csv` si la etapa 9 ya lo escribio."""
    p = RU.TRABAJO / ("lights_%s.csv" % clip)
    if p.is_file() and p.stat().st_size > 0:
        with open(p, encoding="utf-8") as fh:
            filas = [f for f in csv.DictReader(fh) if f.get("cuadro_encendido")]
        if filas:
            return int(min(int(float(f["cuadro_encendido"])) for f in filas)), filas[0].get("via")
        return None, "lights csv sin luces"
    import luces as LU
    filas, via, _fps = LU.lee_clip(video, RU.roi_sede(torneo))
    """La MISMA lectura que la etapa 9 (`luces.lee_clip`): antes esto era una copia de su codigo, y
    dos copias de una regla acaban siendo dos reglas."""
    if not filas:
        return None, via
    return int(min(g["cuadro_encendido"] for g in filas)), via


def _ventana(cal, tf, fps):
    if tf is None or not 0 <= tf < len(cal["H"]):
        return []
    inicio = max(0, tf - int(VENTANA_S * fps))
    fin = min(len(cal["H"]), tf + 2)
    if "cortes" in cal:
        cortes = np.flatnonzero(cal["cortes"][inicio:tf + 1])
        if len(cortes):
            inicio += int(cortes[-1])
        if cal["cortes"][tf + 1:fin].any():
            fin = tf + 1
    return [t for t in range(inicio, fin)
            if np.isfinite(cal["H"][t]).all() and cal["conf"][t] >= CFG_PISTA["min_conf"]]


def analiza(clip, video, torneo=None, completa=False):
    import scouting_v2

    t0 = time.perf_counter()
    r = {"clip": clip}
    with np.load(RU.TRABAJO / ("poses_%s.npz" % clip), allow_pickle=False) as z:
        if "KP" not in z.files:
            r["motivo"] = "poses con otro esquema"
            return r
        KP, SC, B, origen = z["KP"], z["SC"], z["B"], z["origen"]
        W, H, T = int(z["W"]), int(z["H"]), int(z["T"])
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        mask = z["mask"].astype(bool) if "mask" in z else np.ones(T, bool)
        cortes_pose = z["cortes"] if completa and "cortes" in z else None
        tipo = z["tipo"] if "tipo" in z else None
        pres = z["pres"].astype(bool) if "pres" in z else np.isin(origen, (0, 3))
    if completa and cortes_pose is None:
        from luces_v2.video import mascara_cortes
        cortes_pose = mascara_cortes(video, T)
    revision = RU.TRABAJO / f"revision_{clip}.npz"
    if tipo is None and revision.is_file():
        with np.load(revision, allow_pickle=False) as z:
            tipo = z["tipo"] if "tipo" in z else None
    movimiento = RU.TRABAJO / f"movimiento_{clip}.npz"
    if completa and movimiento.is_file():
        # La campaña ya ha comprobado canales, discordancias y tiempos de encendido.
        from evidencia_florete import cargar
        tf = cargar(movimiento)["ancla"]
        with (RU.TRABAJO / f"lights_{clip}.csv").open(encoding="utf-8") as fh:
            via = next(csv.DictReader(fh), {}).get("via")
    else:
        tf, via = cuadro_tocado(clip, video, torneo)
    r.update(cuadro_tocado=tf, via_luz=via)
    if tf is None and not completa:
        r["motivo"] = "sin luz"
        return r
    if tf is not None and not 0 <= tf < T:
        r["motivo"] = "tocado fuera de las poses"
        return r
    k26 = a_halpe(KP, SC)
    Bpx = B * np.array([W, H, W, H])
    # En la campaña, la lectura del aparato solo fija el instante de consulta.
    # La pista se puede medir también antes, después y en clips sin luces.
    hasta = T - 1 if completa else tf
    pf = _rasgos(video, W, H, T, hasta, Bpx, k26, BANDA_ROTULO, cortes=cortes_pose)
    Tn = len(pf.feats)
    pies = np.full((Tn, 2, 2), np.nan, np.float32)
    # -1 ausente, 0 observado, 1 interpolado, 3 redetectado, 4 base de caja.
    procedencia = np.full((Tn, 2), -1, dtype=np.int8)
    alt = np.full((Tn, 2), np.nan, np.float32)
    for t in range(Tn):
        for s in (0, 1):
            if mask[t] and origen[t, s] in (0, 1, 3) and np.isfinite(Bpx[t, s]).all():
                pie = apoyo(k26[t, s])
                if not np.isfinite(pie).all():
                    procedencia[t, s] = 4
                    pie = apoyo(k26[t, s], Bpx[t, s])
                elif origen[t, s] == 1:
                    procedencia[t, s] = 1
                elif pres[t, s]:
                    redetectado = origen[t, s] == 3 or (tipo is not None and tipo[t, s] == 3)
                    procedencia[t, s] = 3 if redetectado else 0
                pies[t, s] = pie
                alt[t, s] = largo_cuerpo(k26[t, s])
    medido = np.isin(procedencia, (0, 3))
    pies_cal = np.where(medido[..., None], pies, np.nan) if completa else pies
    alturas_cal = np.where(medido, alt, np.nan) if completa else alt
    cal = PL.calibrate(pf.feats, pies_cal, alturas_cal, CFG_PISTA, (W, H))
    tq = -1 if tf is None else min(tf, Tn - 1)
    cand = _ventana(cal, tf, fps)
    calibrada = (cal["conf"] >= CFG_PISTA["min_conf"]) & medido.all(1)
    r["via_h"] = "estricta" if cand or calibrada.any() else None
    if completa and not cand and (tf is not None or not calibrada.any()) and medido.all(1).any():
        # Ampliar el campo solo con tres marcas coherentes y anclas repetidas.
        # Ajustar con cuerpos observados, nunca sobre cajas ni poses rellenadas.
        pf2 = _rasgos(video, W, H, T, hasta, Bpx, k26, 0.90, centrales=True, cortes=cortes_pose)
        cal2 = PL.calibrate(pf2.feats, pies_cal, alturas_cal, {**CFG_PISTA, "marcas_centrales": True}, (W, H))
        cand2 = _ventana(cal2, tf, fps)
        recuperada = (cal2["conf"] >= CFG_PISTA["min_conf"]) & medido.all(1)
        if cand2 or recuperada.sum() > calibrada.sum():
            cal, cand, pf = cal2, cand2, pf2
            r["via_h"] = "marcas_centrales"
    elif not completa and tf is not None and not cand and RESPALDO:
        pf2 = _rasgos(video, W, H, T, hasta, Bpx, k26, BANDA_RESPALDO)
        cal2 = PL.calibrate(pf2.feats, pies, alt, CFG_PISTA, (W, H))
        cand = _ventana(cal2, tf, fps)
        if cand:
            cal, pf = cal2, pf2
            r["via_h"] = "rotulo_%.2f" % BANDA_RESPALDO
    Hs, conf = cal["H"], cal["conf"]
    if completa:
        sin_anclas = scouting_v2.rellenos_sin_anclas(origen, mask, cal["cortes"])
        procedencia[sin_anclas] = -1
        pies[sin_anclas] = np.nan
        alt[sin_anclas] = np.nan
    r["frac_cuadros_con_h"] = round(float((conf >= CFG_PISTA["min_conf"]).mean()), 3) if Tn else 0.0
    r["_cal"] = {"H": np.asarray(Hs, np.float32), "conf": np.asarray(conf, np.float32),
                 "metodo": np.array([str(m) for m in cal["method"]]), "pies": pies, "alt": alt,
                 "apoyo_origen": procedencia, "cortes": cal["cortes"],
                 "estabilizacion": PL.estabilizacion(pf.feats, cal["cortes"]),
                 "fps": fps, "W": W, "H_px": H, "cuadro_tocado": tq, "apoyo_medido": medido}
    """Para `GUARDA_H`; `escribe` solo saca las `COLUMNAS`, asi que esto no llega al CSV."""
    if tf is None:
        r.update(motivo="sin luz", s=round(time.perf_counter() - t0, 1))
        return r
    if not completa and not cand and TRIPODE:
        rt = _tripode(pf, pies, alt, tq, fps, W, H)
        if rt is not None:
            xs = rt["xs"]
            r.update(motivo="ok", cuadro_usado=tq, x_izq_m=xs[0], x_der_m=xs[1],
                     x_tocado_m=round(float(rt["x"]), 3), zona=ZONAS[zona(rt["x"])], conf_h=None,
                     metodo_h="tripode", via_h="tripode", s=round(time.perf_counter() - t0, 1))
            return r
    if not cand:
        r["motivo"] = "sin homografia confiable en +-%.1f s del tocado" % VENTANA_S
        r["s"] = round(time.perf_counter() - t0, 1)
        return r
    if completa:
        # Igual que el scout persistido. Un salto descartado por el filtro tampoco
        # puede determinar la zona de la primera luz.
        posiciones, _ = scouting_v2.mediciones(
            r["_cal"]["H"], r["_cal"]["conf"], np.where(medido[..., None], pies, np.nan),
            np.float32(CFG_PISTA["min_conf"]), fps, mask[:Tn], cal["cortes"])
        proyecciones = posiciones[cand]
    else:
        proyecciones, _ = scouting_v2._proyecta(Hs[cand], conf[cand], pies[cand], CFG_PISTA["min_conf"])
    validos = np.isfinite(proyecciones[..., 0])
    disponibles = validos.all(axis=1) if completa else validos.any(axis=1)
    if not disponibles.any():
        r["motivo"] = "sin apoyos proyectables en la ventana"
        return r
    indice = min(np.flatnonzero(disponibles), key=lambda i: abs(cand[i] - tq))
    tt = cand[indice]
    xs = [float(x) if np.isfinite(x) else None for x in proyecciones[indice, :, 0]]
    vx = [x for x in xs if x is not None]
    x = float(np.mean(vx))
    r.update(motivo="ok", cuadro_usado=tt, x_izq_m=xs[0], x_der_m=xs[1], x_tocado_m=round(x, 3),
             zona=ZONAS[zona(x)], conf_h=round(float(conf[tt]), 3), metodo_h=str(cal["method"][tt]),
             s=round(time.perf_counter() - t0, 1))
    return r


def _tripode(pf, pies, alt, tq, fps, W, H):
    """La camara de tripode en el cuadro del tocado; None si no hay ajuste o no pasa la regla."""
    import pista_tripode as PT
    paso = max(1, int(round(fps / 15.0)))
    ini = max(0, tq - int(round(TRIPODE_VENT_S * fps)))
    ventana = list(range(tq, ini - 1, -paso))[::-1]
    ar, va = {}, {}
    for t in ventana:
        ft = pf.feats[t]
        e = cv2.Canny(cv2.GaussianBlur(ft.gray, (3, 3), 0), 30, 90)
        e[ft.valid == 0] = 0
        ar[t] = e > 0
        va[t] = ft.valid > 0
    M = PT.cadena([f.G for f in pf.feats], tq, ventana)
    ev = PT.Evidencia(ar, va, M, pf.feats[0].s, pf.feats[0].gray.shape)
    res = PT.ajusta(ev, pies[tq], alt[tq], W, H)
    return res if PT.acepta(res, *TRIPODE_REGLA) else None


def _rasgos(video, W, H, T, tf, Bpx, k26, banda, centrales=False, cortes=None):
    """Los rasgos de `pista_lineas` hasta el tocado + 3, con la franja del rotulo en `banda`."""
    cap = cv2.VideoCapture(video)
    pf = PL.PisteFeatures({**CFG_VIDEO, "contraste_color": centrales, "paneo": centrales}, (W, H))
    try:
        for t in range(min(T, tf + 3)):
            ok, img = cap.read()
            if not ok:
                raise OSError(f"Vídeo incompleto al calibrar la pista en el cuadro {t}")
            if img.shape[1] != W or img.shape[0] != H:
                img = cv2.resize(img, (W, H))
            okb = np.isfinite(Bpx[t]).all(1)
            rasgo = pf.process(img, Bpx[t][okb].astype(np.float32), banda * H, k26[t][okb])
            if cortes is not None and cortes[t]:
                rasgo.cut = True
                rasgo.G = None
    finally:
        cap.release()
    return pf


def escribe(r):
    p = RU.TRABAJO / ("zona_%s.csv" % r["clip"])
    tmp = p.with_suffix(".csv.part")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerow({k: r.get(k) for k in COLUMNAS})
    tmp.replace(p)
    return p


def guarda_h(r):
    """`pista_h_<clip>.npz` (ver `GUARDA_H`). Solo si la etapa llego a calibrar (hay luz y poses)."""
    c = r.get("_cal")
    if c is None:
        return None
    p = RU.TRABAJO / ("pista_h_%s.npz" % r["clip"])
    tmp = p.with_name(p.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, H=c["H"], conf=c["conf"], metodo=c["metodo"],
                            apoyo_medido=c["apoyo_medido"], apoyo_origen=c["apoyo_origen"],
                            cortes=c["cortes"], via_h=r.get("via_h") or "",
                            estabilizacion=c["estabilizacion"],
                            pies=np.asarray(c["pies"], np.float32), alt=np.asarray(c["alt"], np.float32),
                            fps=np.float64(c["fps"]), W=np.int32(c["W"]), H_px=np.int32(c["H_px"]),
                            cuadro_tocado=np.int32(c["cuadro_tocado"]), cuadro_usado=np.int32(
                                r["cuadro_usado"] if r.get("cuadro_usado") is not None else -1),
                            min_conf=np.float32(CFG_PISTA["min_conf"]))
    tmp.replace(p)
    return p


def corre(clip, ctx):
    """Para `pipeline.py`. Escribe SIEMPRE el CSV, tambien cuando no hay respuesta: un clip sin luz
    es un clip hecho cuya respuesta es `sin luz`, y si no se escribiera se reintentaria sin fin."""
    r = analiza(clip, ctx["video"], ctx.get("torneo"), completa=ctx.get("pista_completa", False))
    if FUSION and r.get("cuadro_tocado") is not None:
        try:
            import angulo_lejano as AL
            ra = AL.rasgos(clip, r, ctx["video"])
            r.update(ang_lejano=None if ra["ang"] is None else round(ra["ang"], 6),
                     desp_pies_m=None if ra["desp"] is None else round(ra["desp"], 6),
                     dos_pies=ra["dos_pies"])
        except Exception as ex:
            print("%s: rasgos del angulo no medidos (%s)" % (clip, type(ex).__name__))
        if r.get("motivo") == "ok":
            r.update(x_final_m=r.get("x_tocado_m"), zona_final=r.get("zona"),
                     via_zona="pendiente_torneo")
    if GUARDA_H:
        guarda_h(r)
    escribe(r)
    return "%s%s" % (r.get("motivo"), (" x=%.2f m %s" % (r["x_tocado_m"], r["zona"]))
                     if r.get("motivo") == "ok" else "")


if __name__ == "__main__":
    import catalogo as CA
    df = CA.manifiesto().set_index("clip_id")
    for c in sys.argv[1:]:
        print(c, corre(c, {"video": RU.video(c), "torneo": df.loc[c, "torneo"] if c in df.index else None}))
