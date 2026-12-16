"""Perfiles privados por tirador, torneo y pareja. La unidad de análisis es el fragmento."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter

import numpy as np
import pandas as pd
from filelock import FileLock

import campana as C
import catalogo
import evidencia_florete as EV
import rutas as RU
import scouting

FORMATO = "fencingly.campana/1"
GRUPOS = ("inicio", "rival_inicia", "neutro", "campo_propio", "centro", "campo_rival")
GESTOS = ("marcha", "romper", "fondo", "alto")
COLUMNAS_EVENTOS = ["ultimo_gesto_pies", "s_utiles", "escala_publicable"]
CLAVES = ["clip", "lado"]


def numero(x, decimales=3):
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), decimales)


def leer_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def trayectoria(d, ancla):
    """Muestras a 8 Hz, más el ancla exacta. El eje de imagen se expresa en porcentaje."""
    with np.load(C.archivo(d, "poses"), allow_pickle=False) as z:
        fps = float(z["fps"])
        mask, origen, cajas = z["mask"], z["origen"], z["B"]
        observado = mask[:, None] & np.isin(origen, (0, 3)) & z["pres"]
    t = len(mask)
    centro = (cajas[..., 0] + cajas[..., 2]) * 50
    imagen = np.where(observado & (centro >= 0) & (centro <= 100), centro, np.nan)
    metros = np.full((t, 2), np.nan)
    estado = np.full((t, 2), -1, dtype=np.int8)
    if "scout" in C.leer(d)["etapas"]["pista"]["archivos"]:
        with np.load(C.archivo(d, "scout"), allow_pickle=False) as z:
            n = len(z["x"])
            if n > t or not np.isclose(z["fps"], fps):
                raise ValueError("La pista y las poses tienen cadencias o duraciones incompatibles")
            estado[:n], metros[:n] = z["estado"], z["x"]
        # En salidas antiguas el apoyo de una pose rellenada podía parecer medido.
        estado[(estado == 0) & ~observado] = -1
        estado[~np.isfinite(metros) | ~mask[:, None]] = -1
        metros[estado == -1] = np.nan
    dobles = (estado == 0).all(1)
    sep = metros[dobles, 1] - metros[dobles, 0]
    pasos = set(range(0, t, max(1, round(fps / 8), math.ceil(t / 160))))
    pasos.add(t - 1)
    if ancla is not None:
        pasos.add(ancla)
    serie = []
    for k in sorted(pasos):
        serie.append([k, numero(imagen[k, 0], 2), numero(imagen[k, 1], 2),
                      numero(metros[k, 0]), numero(metros[k, 1]),
                      int(estado[k, 0]), int(estado[k, 1])])
    return {
        "fps": fps, "cuadros": t, "utiles": int(mask.sum()),
        "poses_observadas": int(observado.all(1).sum()),
        "pista_medida": int(dobles.sum()),
        "separacion_m": numero(np.median(sep)) if len(sep) else None,
        "serie": serie,
    }


def eventos(d, etapas):
    """Último movimiento de pies por lado con escala, posición y pose fiables."""
    if etapas["eventos"]["resultado"] == "sin_eventos":
        return []
    pc, = leer_csv(C.archivo(d, "posicion_clip"))
    serie = leer_csv(C.archivo(d, "serie_eventos"))
    salida = []
    for lado in (0, 1):
        validos = [e for e in serie if e["lado"] == str(lado) and e["tipo"] in GESTOS
                   and e["lado_valido"] == "True" and e["pose_fiable"] == "True"
                   and e["publicable"] == "True"]
        gesto = max(validos, key=lambda e: int(e["cuadro_inicio"]))["tipo"] if validos else None
        salida.append({"clip": d.name, "lado": lado, "s_utiles": float(pc["s_utiles"] or "nan"),
                       "escala_publicable": pc["publicable"] == "True",
                       "ultimo_gesto_pies": gesto if pc["publicable"] == "True" else None})
    return salida


def detalle(d, datos, m, predictor):
    from modelo_florete import estimar, particion

    e = EV.cargar(C.archivo(d, "movimiento"))
    pred = estimar(e, predictor)
    zona, = leer_csv(C.archivo(d, "zona"))
    resumen = trayectoria(d, e["ancla"])
    resumen.update(
        id=d.name, torneo=datos["torneo"], lectura=e["lectura"], ancla=e["ancla"],
        fraccion_observada=round(e["cobertura"], 4),
        fraccion_manos=round(e["cobertura_manos"], 4), estimacion=pred,
        via_luz=zona.get("via_luz") or None, via_pista=zona.get("via_h") or None,
        tiradores=[None, None], punto=None, inicio=None, zona_humana=None, grupo=None,
    )
    if m is not None:
        resumen.update(tiradores=[m.fotl_name, m.fotr_name], punto=m.touch or None,
                       inicio=m.initiated or None, zona_humana=m.strip_location or None,
                       grupo=particion(m.torneo) if predictor else None)
    return resumen


def campana(raiz, man, predictor, limite, filtro):
    """Incluye solo publicaciones íntegras. Los MP4 propios no heredan nombres ni puntos."""
    cuenta = Counter()
    detalles, medidas, gestos = [], [], []
    indice = man.set_index("clip_id")
    for d in C.directorios(raiz):
        with FileLock(str(d / "sesion.lock"), timeout=30):
            datos = C.leer(d)
            propio = datos.get("fuente") == "propio"
            if filtro and d.name not in indice.index:
                continue
            n = C.completas(d, datos)
            if n < len(C.ETAPAS):
                if C.necesita_actualizar(datos, n):
                    cuenta["por_actualizar"] += 1
                elif not datos or n < len(datos["etapas"]):
                    cuenta["danados"] += 1
                elif datos.get("error"):
                    cuenta["errores"] += 1
                else:
                    cuenta["pendientes"] += 1
                continue
            m = None if propio else indice.loc[d.name]
            if m is not None and m.torneo != datos["torneo"]:
                raise ValueError(f"El torneo ha cambiado en el catálogo para {d.name}")
            r = detalle(d, datos, m, predictor)
            gestos.extend(eventos(d, datos["etapas"]))
            medidas.append({"clip": d.name, "lectura": r["lectura"],
                            "poses_observadas": r["poses_observadas"], "pista_medida": r["pista_medida"],
                            "separacion_m": r["separacion_m"], "estimacion": r["estimacion"]["lado"],
                            "motivo": r["estimacion"]["motivo"], "confianza": r["estimacion"]["confianza"]})
            if len(detalles) < limite:
                detalles.append(r)
            cuenta["completos"] += 1
            if propio:
                cuenta["propios"] += 1
    ids = {r["clip"] for r in medidas}
    seleccion = man.loc[man.clip_id.isin(ids)]
    filas = lados(seleccion)
    if medidas:
        filas = filas.merge(pd.DataFrame(medidas), how="left", on="clip", validate="many_to_one")
    if gestos:
        filas = filas.merge(pd.DataFrame(gestos), how="left", on=CLAVES, validate="one_to_one")
    return filas, detalles, dict(cuenta)


def lados(man):
    """Dos filas por clip. Un doble y un resultado ausente quedan fuera de la tasa de puntos."""
    partes = []
    for lado, (yo, rival, etiqueta) in enumerate((("fotl", "fotr", "left"), ("fotr", "fotl", "right"))):
        parte = pd.DataFrame({
            "clip": man.clip_id, "lado": lado, "torneo": man.torneo, "modalidad": man.event_type,
            "tirador": man[yo + "_name"], "rival": man[rival + "_name"],
            "marcador_propio": man[etiqueta + "_score"],
            "marcador_rival": man["right_score" if lado == 0 else "left_score"],
            "resultado": man.touch, "inicio_humano": man.initiated, "zona_humana": man.strip_location,
        })
        parte["decidido"] = man.touch.isin(("left", "right"))
        parte["marca"] = man.touch.eq(etiqueta).where(parte.decidido).astype("boolean")
        parte["inicio"] = man.initiated.eq(yo)
        parte["rival_inicia"] = man.initiated.eq(rival)
        parte["neutro"] = man.initiated.eq("neither")
        parte["campo_propio"] = man.strip_location.isin([yo + "_half", yo + "_warning_box"])
        parte["campo_rival"] = man.strip_location.isin([rival + "_half", rival + "_warning_box"])
        parte["centro"] = man.strip_location.eq("middle")
        partes.append(parte)
    df = pd.concat(partes, ignore_index=True).sort_values(CLAVES, ignore_index=True)
    if len(df):
        df["asalto"] = scouting.asalto_id(df)
    return df


def perfiles(filas):
    """Denominadores separados para marcador, anotaciones, posición y últimos pasos."""
    validas = (filas.tirador != "") & (filas.rival != "") & (filas.tirador != filas.rival)
    df = filas.loc[validas].copy()
    df["clips"] = 1
    df["decididos"] = df.decidido.astype(int)
    df["puntos"] = df.marca.fillna(False).astype(int)
    df["dobles"] = df.resultado.eq("double").astype(int)
    campos = ["clips", "decididos", "puntos", "dobles"]
    if "ultimo_gesto_pies" in df:
        for gesto in GESTOS:
            df[gesto] = df.ultimo_gesto_pies.eq(gesto).fillna(False)
    for nombre in GRUPOS + GESTOS:
        if nombre not in df:
            continue
        df["n_" + nombre] = (df[nombre] & df.decidido).astype(int)
        df["puntos_" + nombre] = df["n_" + nombre] * df.puntos
        campos += ["n_" + nombre, "puntos_" + nombre]
    if "separacion_m" in df:
        df["con_pista"] = df.separacion_m.notna().astype(int)
        campos.append("con_pista")
    def agrupar(claves):
        grupos = df.groupby(claves, dropna=False, sort=True)
        r = grupos[campos].sum()
        r["marca_frac"] = r.puntos.div(r.decididos.where(r.decididos > 0)).round(5)
        if "separacion_m" in df:
            r["separacion_mediana_m"] = grupos.separacion_m.median().round(3)
        return r.reset_index()
    return agrupar(["tirador"]), agrupar(["torneo", "modalidad", "tirador", "rival"])


def seleccionar(man, torneo, tirador):
    valido = (man.status == "valid") & (man.weapon == "foil")
    if torneo:
        valido &= man.torneo.eq(torneo)
    if tirador:
        nombre = tirador.strip().casefold()
        valido &= (man.fotl_name.str.casefold() == nombre) | (man.fotr_name.str.casefold() == nombre)
    return man.loc[valido]


def exportar(args):
    man = seleccionar(catalogo.manifiesto(), args.torneo, args.tirador)
    detalles, cuenta, modelo = [], {}, None
    if args.fuente == "campana":
        predictor = None
        if args.modelo:
            import modelo_florete
            predictor = modelo_florete.cargar(args.trabajo, args.modelo)
            inf = predictor[1]
            modelo = {k: inf[k] for k in ("tipo", "huella", "umbral", "habilitado")}
            modelo["prueba"] = {k: inf["prueba"][k] for k in ("n", "aciertos", "aceptados", "aciertos_aceptados")}
        filas, detalles, cuenta = campana(args.trabajo, man, predictor, args.max_detalles,
                                         bool(args.torneo or args.tirador))
    else:
        if args.modelo:
            raise SystemExit("El modelo necesita las mediciones de una campaña")
        if args.fuente == "historico":
            original = pd.read_csv(RU.DATOS / "scouting/clip_tirador.csv", low_memory=False)
            original = original.loc[original.arma.eq("foil")].copy()
            original.loc[~(original.lado_valido & original.escala_publicable),
                         "ultimo_gesto_pies"] = None
            filas = lados(man.loc[man.clip_id.isin(original["clip"])])
            filas = filas.merge(original[CLAVES + COLUMNAS_EVENTOS], on=CLAVES, how="left",
                                validate="one_to_one")
        else:
            filas = lados(man)
        cuenta["completos"] = int(filas["clip"].nunique())
    if not cuenta.get("completos"):
        raise SystemExit(f"Sin clips completos en esta selección. Estado: {cuenta}")
    ti, asaltos = perfiles(filas)
    cuenta["sin_identidad"] = int((len(filas) - ti.clips.sum()) // 2)
    destino = args.trabajo / "informes" / args.fuente
    destino.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destino / "sesion.lock"), timeout=0):
        for nombre, df in (("clip_tirador", filas), ("tiradores", ti), ("asaltos", asaltos)):
            p = destino / (nombre + ".csv")
            tmp = p.with_suffix(".csv.part")
            df.to_csv(tmp, index=False)
            tmp.replace(p)
        C.escribe_json(destino / "visor.json", {
            "formato": FORMATO, "arma": "foil", "fuente": args.fuente, "estado": cuenta,
            "modelo": modelo, "tiradores": json.loads(ti.to_json(orient="records")),
            "asaltos": json.loads(asaltos.to_json(orient="records")), "clips": detalles,
        })
    print(destino, cuenta, len(ti), "tiradores,", len(detalles), "detalles")
    for r in detalles[:10]:
        print(r["id"], r["lectura"], r["estimacion"])
    return int(bool(cuenta.get("errores") or cuenta.get("danados")))
