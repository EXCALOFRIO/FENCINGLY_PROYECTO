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
from etiquetador import CADERAS, CODOS, HOMBROS, MANOS_RAIZ, RODILLAS, TOBILLOS

FORMATO = "fencingly.campana/1"
GRUPOS = ("inicio", "rival_inicia", "neutro", "campo_propio", "centro", "campo_rival",
          "ventaja", "empate", "desventaja")
ARTICULACIONES = HOMBROS + CODOS + MANOS_RAIZ + CADERAS + RODILLAS + TOBILLOS
GESTOS = ("marcha", "romper", "fondo", "alto")
CLAVES = ["clip", "lado"]


def numero(x, decimales=3):
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), decimales)


def leer_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pose_visor(z, pasos, observado):
    """Solo articulaciones observadas. Coordenadas en píxeles y confianza bruta del detector."""
    ancho, alto = int(z["W"]), int(z["H"])
    kp = z["KP"][pasos][:, :, ARTICULACIONES]
    sc = z["SC"][pasos][:, :, ARTICULACIONES]
    visibles = (observado[pasos, :, None] & np.isfinite(sc) & (sc >= 0.3)
                & (kp >= 0).all(-1) & (kp < [ancho, alto]).all(-1))
    puntos = np.concatenate((kp, sc[..., None]), axis=-1).astype(float)
    puntos[:, :, :, :2] = np.round(puntos[:, :, :, :2], 1)
    puntos[:, :, :, 2] = np.round(puntos[:, :, :, 2], 3)
    resultado = puntos.astype(object)
    resultado[~visibles] = None
    return {"width": ancho, "height": alto, "frames": resultado.tolist()}


def trayectoria(d, instantes, incluir_muestras=True):
    """Hasta 8 Hz más las luces, movimientos y cortes. El eje de imagen se da en porcentaje."""
    with np.load(C.archivo(d, "poses"), allow_pickle=False) as z:
        fps = float(z["fps"])
        mask, origen, cajas = z["mask"], z["origen"], z["B"]
        observado = mask[:, None] & np.isin(origen, (0, 3)) & z["pres"]
        tipo = z["tipo"] if "tipo" in z else None
        cortes = np.flatnonzero(z["cortes"]).tolist() if "cortes" in z else []
    if tipo is None:
        with np.load(C.archivo(d, "revision"), allow_pickle=False) as revision:
            tipo = revision["tipo"]
    origen[observado & (tipo == 3)] = 3
    origen[~observado & np.isin(origen, (0, 3))] = -1
    origen[~mask] = -1
    t = len(mask)
    centro = (cajas[..., 0] + cajas[..., 2]) * 50
    imagen = np.where(observado & (centro >= 0) & (centro <= 100), centro, np.nan)
    metros = np.full((t, 2), np.nan)
    estado = np.full((t, 2), -1, dtype=np.int8)
    apoyo = np.full_like(estado, -1)
    calibrada = np.zeros(t, bool)
    if "scout" in C.leer(d)["etapas"]["pista"]["archivos"]:
        with np.load(C.archivo(d, "pista_h"), allow_pickle=False) as pista:
            apoyo[:] = pista["apoyo_origen"]
            import scouting_v2
            calibrada = scouting_v2.homografias_validas(pista["H"], pista["conf"], pista["min_conf"]) & mask
            cambios = pista["cortes"]
            cortes = np.flatnonzero(cambios).tolist()
            origen[scouting_v2.rellenos_sin_anclas(origen, mask, cambios)] = -1
        with np.load(C.archivo(d, "scout"), allow_pickle=False) as z:
            n = len(z["x"])
            if n > t or not np.isclose(z["fps"], fps):
                raise ValueError("La pista y las poses tienen cadencias o duraciones incompatibles")
            estado[:n], metros[:n] = z["estado"], z["x"]
        # En salidas antiguas el apoyo de una pose rellenada podía parecer medido.
        medido = observado & np.isin(apoyo, (0, 3)) & calibrada[:, None]
        estado[(estado == 0) & ~medido] = -1
        estado[~np.isfinite(metros) | ~mask[:, None]] = -1
        # El relleno entre dos mediciones del mismo plano no usa la homografía del hueco.
        estado[scouting_v2.rellenos_sin_anclas(estado, mask, cambios)] = -1
        metros[estado == -1] = np.nan
    dobles = (estado == 0).all(1)
    interpoladas = (estado >= 0).all(1) & ~dobles
    sep = metros[dobles, 1] - metros[dobles, 0]
    resumen = {
        "fps": fps, "cuadros": t, "utiles": int(mask.sum()),
        "poses_observadas": int(observado.all(1).sum()),
        "pista_medida": int(dobles.sum()),
        "separacion_m": numero(np.median(sep)) if len(sep) else None,
        "pista_interpolada": int(interpoladas.sum()),
        "pista_interpolada_sin_homografia": int((interpoladas & ~calibrada).sum()),
        "con_homografia": int(calibrada.sum()), "cortes": cortes,
    }
    if not incluir_muestras:
        return resumen
    regulares = range(0, t, max(1, round(fps / 8), math.ceil(t / 160)))
    pasos = sorted(set(regulares).union(cortes, instantes, [t - 1]))
    if pasos[0] < 0 or pasos[-1] >= t:
        raise ValueError("Instante fuera de la duración del vídeo")
    serie = []
    procedencia = []
    for k in pasos:
        serie.append([k, numero(imagen[k, 0], 2), numero(imagen[k, 1], 2),
                      numero(metros[k, 0]), numero(metros[k, 1]),
                      int(estado[k, 0]), int(estado[k, 1])])
        procedencia.append([*origen[k].tolist(), *apoyo[k].tolist(), bool(calibrada[k])])
    with np.load(C.archivo(d, "poses"), allow_pickle=False) as z:
        resumen.update(serie=serie, procedencia=procedencia, pose=pose_visor(z, pasos, observado))
    return resumen


def evento_publicable(fila):
    """Las campañas anteriores podían heredar la aprobación del clip completo."""
    return fila.get("publicable") == "True" and all(
        fila.get(k) == "True" for k in C.CONTROLES_EVENTO)


def eventos(d, etapas, ancla, cortes, serie):
    """Último movimiento de pies por lado con escala, posición y pose fiables."""
    if etapas["eventos"]["resultado"] == "sin_eventos":
        return [], {"sin_eventos": True}
    pc, = leer_csv(C.archivo(d, "posicion_clip"))
    controles = {k: pc[k] == "True" if pc.get(k) in ("True", "False") else None
                 for k in ("pasa_dpies", "pasa_transv", "pasa_fuera", "fisica_completa")}
    escala = pc["publicable"] == "True" and all(controles.values())
    aptos = [e for e in serie if evento_publicable(e)] if escala else []
    salida = []
    desde = max((k for k in cortes if ancla is not None and k <= ancla), default=0)
    for lado in (0, 1):
        validos = [e for e in aptos if ancla is not None and int(e["cuadro_fin"]) <= ancla
                   and int(e["cuadro_inicio"]) >= desde
                   and e["lado"] == str(lado) and e["tipo"] in GESTOS]
        gesto = max(validos, key=lambda e: int(e["cuadro_inicio"]))["tipo"] if validos else None
        salida.append({"clip": d.name, "lado": lado, "s_utiles": float(pc["s_utiles"] or "nan"),
                       "escala_publicable": escala, "ultimo_gesto_pies": gesto})
    controles["eventos"] = len(serie)
    controles["eventos_medidos"] = sum(e.get("pista_medida") == "True" for e in serie)
    # El visor resume todo el clip. Solo el último gesto para los perfiles se limita al ancla.
    controles["eventos_publicables"] = len(aptos)
    return salida, controles


def detalle(d, datos, m, predictor, incluir_muestras=True):
    from modelo_florete import estimar, particion

    e = EV.cargar(C.archivo(d, "movimiento"))
    pred = estimar(e, predictor)
    zona, = leer_csv(C.archivo(d, "zona"))
    encendidos = [None, None]
    if e["ancla"] is not None:
        for luz in leer_csv(C.archivo(d, "lights")):
            if luz.get("lado") in ("L", "R"):
                encendidos[int(luz["lado"] == "R")] = int(float(luz["cuadro_encendido"]))
    serie = []
    if datos["etapas"]["eventos"]["resultado"] != "sin_eventos":
        serie = leer_csv(C.archivo(d, "serie_eventos"))
    pasos = [f for f in serie if f["tipo"] in GESTOS and f["lado"] in ("0", "1")]
    instantes = [k for k in encendidos if k is not None] + [int(f["cuadro_inicio"]) for f in pasos]
    resumen = trayectoria(d, instantes, incluir_muestras)
    gestos, controles = eventos(d, datos["etapas"], e["ancla"], resumen["cortes"], serie)
    escala = bool(gestos and gestos[0]["escala_publicable"])
    movimientos = [{"tipo": f["tipo"], "lado": int(f["lado"]), "inicio": int(f["cuadro_inicio"]),
                    "fin": int(f["cuadro_fin"]), "publicable": escala and evento_publicable(f)}
                   for f in pasos]
    resumen.update(
        id=d.name, torneo=datos["torneo"], lectura=e["lectura"], ancla=e["ancla"],
        sha256_video=datos["sha256_video"], controles=controles, movimientos=movimientos,
        encendidos=encendidos, escala_publicable=escala,
        zona_estimada=zona.get("zona") or None,
        cuadro_zona=int(zona["cuadro_usado"]) if zona.get("cuadro_usado") else None,
        modalidad=m.event_type if m is not None else None,
        marcador=[None, None],
        fraccion_observada=round(e["cobertura"], 4),
        fraccion_manos=round(e["cobertura_manos"], 4), estimacion=pred,
        via_luz=zona.get("via_luz") or None, via_pista=zona.get("via_h") or None,
        tiradores=[None, None], punto=None, inicio=None, zona_humana=None, grupo=None,
    )
    if m is not None:
        resumen.update(tiradores=[m.fotl_name, m.fotr_name], punto=m.touch or None,
                       marcador=[int(x) if pd.notna(x) else None for x in (m.left_score, m.right_score)],
                       inicio=m.initiated or None, zona_humana=m.strip_location or None,
                       grupo=particion(m.torneo) if predictor else None)
    return resumen, gestos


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
            r, movimientos = detalle(d, datos, m, predictor, len(detalles) < limite)
            gestos.extend(movimientos)
            medidas.append({"clip": d.name, "lectura": r["lectura"], "ancla": r["ancla"],
                            "via_luz": r["via_luz"], "via_pista": r["via_pista"],
                            "fraccion_observada": r["fraccion_observada"],
                            "fraccion_manos": r["fraccion_manos"], "cuadros_utiles": r["utiles"],
                            "pista_interpolada": r["pista_interpolada"], "con_homografia": r["con_homografia"],
                            "pista_interpolada_sin_homografia": r["pista_interpolada_sin_homografia"],
                            "objetivo": r["estimacion"]["objetivo"],
                            "poses_observadas": r["poses_observadas"], "pista_medida": r["pista_medida"],
                            "separacion_m": r["separacion_m"] if r["escala_publicable"] else None,
                            "estimacion": r["estimacion"]["lado"],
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
        # El marcador del catálogo es posterior al punto. Excluir relevos y lecturas imposibles.
        propio = parte.marcador_propio - man.touch.eq(etiqueta).astype(int)
        otro = parte.marcador_rival - man.touch.eq("right" if lado == 0 else "left").astype(int)
        valido = (man.event_type.eq("individual") & parte.decidido
                  & propio.between(0, 14) & otro.between(0, 14)).fillna(False)
        parte["ventaja"] = valido & (propio > otro)
        parte["empate"] = valido & (propio == otro)
        parte["desventaja"] = valido & (propio < otro)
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


def resumen_prueba(prueba):
    """Los primeros modelos v1 solo incluían la proporción de aciertos."""
    resumen = {}
    for total, proporcion, cuenta in (("n", "acierto", "aciertos"),
                                     ("aceptados", "acierto_aceptados", "aciertos_aceptados")):
        n = prueba[total]
        resumen[total] = n
        if cuenta in prueba:
            resumen[cuenta] = prueba[cuenta]
        elif n == 0:
            resumen[cuenta] = 0
        else:
            # La versión original guardaba tasas sin redondear.
            valor = n * prueba[proporcion]
            if not 0 <= valor <= n or not math.isclose(valor, round(valor), abs_tol=1e-4):
                raise ValueError(f"La tasa {proporcion} no corresponde al tamaño de la muestra")
            resumen[cuenta] = round(valor)
    return resumen


def exportar(args):
    man = seleccionar(catalogo.manifiesto(), args.torneo, args.tirador)
    detalles, cuenta, modelo = [], {}, None
    if args.fuente == "campana":
        predictor = None
        if args.modelo:
            import modelo_florete
            predictor = modelo_florete.cargar(args.trabajo, args.modelo)
            inf = predictor[1]
            modelo = {k: inf[k] for k in ("tipo", "objetivo", "huella", "umbral", "habilitado")}
            modelo["prueba"] = resumen_prueba(inf["prueba"])
        filas, detalles, cuenta = campana(args.trabajo, man, predictor, args.max_detalles,
                                         bool(args.torneo or args.tirador))
    else:
        if args.modelo:
            raise SystemExit("El modelo necesita las mediciones de una campaña")
        if args.fuente == "historico":
            # El resumen histórico solo certifica la escala por clip. Su último gesto
            # carece de controles por evento y de posición temporal respecto a las luces.
            original = pd.read_csv(RU.DATOS / "scouting/clip_tirador.csv",
                                   usecols=CLAVES + ["arma", "s_utiles", "escala_publicable", "lado_valido"])
            original = original.loc[original.arma.eq("foil")].drop(columns="arma")
            filas = lados(man.loc[man.clip_id.isin(original["clip"])])
            filas = filas.merge(original, on=CLAVES, how="left", validate="one_to_one")
        else:
            filas = lados(man)
        cuenta["completos"] = int(filas["clip"].nunique())
    if not cuenta.get("completos"):
        raise SystemExit(f"Sin clips completos en esta selección. Estado: {cuenta}")
    ti, asaltos = perfiles(filas)
    cuenta["sin_identidad"] = int((len(filas) - ti.clips.sum()) // 2)
    destino = args.trabajo / "informes" / args.fuente
    destino.mkdir(parents=True, exist_ok=True)
    visor = {
        "formato": FORMATO, "arma": "foil", "fuente": args.fuente, "estado": cuenta,
        "modelo": modelo, "tiradores": json.loads(ti.to_json(orient="records")),
        "asaltos": json.loads(asaltos.to_json(orient="records")), "clips": detalles,
    }
    with FileLock(str(destino / "sesion.lock"), timeout=0):
        # Comprobar todos los formatos antes de sustituir el informe previo.
        archivos = []
        for nombre, df in (("clip_tirador", filas), ("tiradores", ti), ("asaltos", asaltos)):
            p = destino / (nombre + ".csv")
            tmp = p.with_suffix(".csv.part")
            df.to_csv(tmp, index=False)
            archivos.append((tmp, p))
        temporal = C.prepara_json(destino / "visor.json", visor, compacto=True)
        for tmp, p in archivos:
            tmp.replace(p)
        temporal.replace(destino / "visor.json")
    print(destino, cuenta, len(ti), "tiradores,", len(detalles), "detalles")
    for r in detalles[:10]:
        print(r["id"], r["lectura"], r["estimacion"])
    return int(bool(cuenta.get("errores") or cuenta.get("danados")))
