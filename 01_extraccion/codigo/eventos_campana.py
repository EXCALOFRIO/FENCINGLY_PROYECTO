"""Eventos corporales de la campaña con la pareja y la pista ya publicadas."""
from __future__ import annotations

import numpy as np

import campana
import grafica_pista
import pista
import posicion
import scouting_v2
from zona_tocado import CFG_PISTA, a_halpe, apoyos_pies


def apoyos(scout, cal, poses):
    """El centro es exactamente el de scout. Los pies individuales requieren pose medida."""
    estado = scout["estado"]
    centro = np.stack([scout["x"], scout["y"]], axis=-1)
    medidos = estado == scouting_v2.ESTADO_MEDIDO
    pixeles = np.full((2, *centro.shape), np.nan)
    puntos = a_halpe(poses["KP"], poses["SC"])
    for k, lado in zip(*np.nonzero(medidos)):
        pixeles[:, k, lado] = apoyos_pies(puntos[k, lado])
    pies = [scouting_v2._proyecta(cal["H"], cal["conf"], p, float(cal["min_conf"]))[0]
            for p in pixeles]
    return posicion.resumen_apoyos(centro, *pies, estado, scout["util"])


def eventos_por_tramo(res, ap, fps, poses, cortes):
    """Comparte las referencias del clip, pero aísla velocidades y ventanas por plano."""
    r = res["_r"]
    tramos = [s for s in scouting_v2.tramos(r["mask"], cortes) if s.stop - s.start >= 12]
    if not tramos:
        return []
    guardia = posicion.guardia_clip(ap["dpies"], r["mask"]) if ap is not None else None
    eventos = []
    for tramo in tramos:
        n = tramo.stop - tramo.start
        pareja = dict(T=n, W=r["W"], H=r["H"], B=r["B"][tramo],
                      pres=r["pres"][tramo], mask=r["mask"][tramo])
        plano = {"_r": pareja, "_Mk": res["_Mk"][tramo]}
        if ap is None:
            detectados = posicion.eventos_sin_homografia(plano, fps)
        else:
            posturas = {k: poses[k][tramo] for k in ("KP", "SC", "origen")}
            posiciones = {k: ap[k][tramo] for k in ("C", "P1", "P2", "dpies")}
            detectados = posicion.eventos(posiciones, pareja, fps, posturas, res=plano,
                                          guardia=guardia, eje_brazo=None)
        for evento in detectados:
            for campo in ("inicio", "fin", "cuadro"):
                evento[campo] += int(tramo.start)
            eventos.append(evento)
    centro = ap["C"] if ap is not None else np.full((r["T"], 2, 2), np.nan)
    acciones = [e for e in eventos if e["tipo"] == "accion"]
    eventos += posicion._brazos(poses, r, centro, np.flatnonzero(r["mask"]),
                                acciones=acciones, tramos=tramos)
    eventos.sort(key=lambda e: (e["cuadro"], e["lado"]))
    return eventos


def procesa(clip):
    ruta = campana.local(clip, "scout")
    if not ruta.is_file():
        return None
    r = pista._pareja_guardada(clip)
    poses = posicion.carga_poses(clip)
    if r is None or poses is None:
        raise ValueError("Revisión de pareja incompatible con las poses")
    with np.load(ruta, allow_pickle=False) as scout, np.load(
            campana.local(clip, "pista_h"), allow_pickle=False) as cal:
        fps = float(scout["fps"])
        cortes = cal["cortes"]
        r["mask"] = scout["util"].astype(bool)
        if len(r["mask"]) != r["T"] or len(cortes) != r["T"]:
            raise ValueError("Duración de pista incompatible con la pareja")
        if r["mask"].sum() < 12:
            return None
        sin_anclas = scouting_v2.rellenos_sin_anclas(poses["origen"], r["mask"], cortes)
        poses["origen"][sin_anclas] = -1
        poses["KP"][sin_anclas] = np.nan
        poses["SC"][sin_anclas] = 0
        via = str(cal["via_h"])
        res = {"_r": r, "_Mk": cal["estabilizacion"]}
        medidos = scout["estado"] == scouting_v2.ESTADO_MEDIDO
        ap = apoyos(scout, cal, poses) if medidos.all(1).sum() >= 12 else None

    ruido = {}
    publicable = False
    eventos = eventos_por_tramo(res, ap, fps, poses, cortes)
    if ap is None:
        datos = {"C": np.full((r["T"], 2, 2), np.nan)}
    else:
        datos = ap
        ruido = posicion.ruido(ap["C"], r["mask"], fps)
        fisica = posicion.controles_fisicos(ap, medidos.all(1), CFG_PISTA["width_m"], centrada=True)
        ruido.update(fisica)
        # Los controles de movimiento no validan por sí solos la identidad de las marcas.
        publicable = bool(via == "estricta" and fisica["pasa_fisica"]
                         and fisica["fisica_completa"] and not ap["cruces"])
    eventos = [e for e in eventos if not cortes[e["inicio"] + 1:e["fin"] + 1].any()
               and r["mask"][e["inicio"]:e["fin"] + 1].all()]
    if ap is None and not eventos:
        return None
    extra = {"publicable": publicable, "via_pista": via, "sin_homografia": ap is None,
             "x_origen_m": 0.0 if ap is not None else None}
    serie = posicion.serie(eventos, datos, clip, fps, poses, extra=extra, radio=0)
    for fila in serie:
        lado = fila["lado"]
        tramo = slice(fila["cuadro_inicio"], fila["cuadro_fin"] + 1)
        fila["pista_medida"] = bool(ap is not None and lado >= 0 and medidos[tramo, lado].all())
        fila["publicable"] = publicable and all(fila.get(k) is True for k in campana.CONTROLES_EVENTO)
    # El origen ya lo fijó la calibración. No recentrar la pista en los tiradores.
    return grafica_pista.fila_posicion({
        "res": res, "ap": ap, "ev": eventos, "fps": fps, "ruido": ruido, "serie": serie,
        "ancla": {"fiable": None}, "publicable": publicable, "puerta_dos_lados": None,
        "cuadros_utiles": int(r["mask"].sum()),
    }, clip)
