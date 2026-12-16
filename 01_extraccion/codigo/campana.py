"""Extracción por clip con etapas reanudables y resultados privados en disco o Drive."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

import rutas as RU

DEMO = ("AcrobaticTightAfricanhornbill", "AbandonedBigheartedAmericancicada",
        "BabyishIdioticCockerspaniel")
VERSION = 1
# Las únicas salidas opcionales corresponden a mediciones que pueden faltar legítimamente.
SALIDAS = {
    "pareja": ("revision", "detx"),
    "poses": ("poses",),
    "luces": ("lights", "movimiento"),
    "pista": ("zona", "pista_h", "scout"),
    "eventos": ("posicion_clip", "serie_eventos", "eventos"),
}
ETAPAS = tuple(SALIDAS)
# La versión del estado describe su estructura. Cada etapa tiene además su
# propia revisión de cálculo, para conservar las detecciones y las poses caras.
REVISION = {"luces": 3, "pista": 8, "eventos": 6}
NPZ = {"revision", "detx", "poses", "pista_h", "scout", "movimiento"}
CONTROLES_EVENTO = ("lado_valido", "pose_fiable", "pista_medida", "fisica_evento")


def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


@lru_cache(maxsize=1)
def entorno():
    """Registra las versiones reales. Un clip puede terminarse en varias sesiones."""
    versiones = {"python": sys.version.split()[0]}
    for paquete in ("torch", "torchvision", "transformers", "ultralytics", "numpy",
                    "opencv-python", "opencv-python-headless", "scipy", "pandas"):
        try:
            versiones[paquete] = importlib.metadata.version(paquete)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versiones


def prepara_json(p, datos, *, compacto=False):
    p.parent.mkdir(exist_ok=True, parents=True)
    temporal = p.with_name(p.name + ".part")
    with temporal.open("w", encoding="utf-8") as f:
        formato = {"separators": (",", ":")} if compacto else {"indent": 2}
        json.dump(datos, f, ensure_ascii=False, allow_nan=False, **formato)
        f.write("\n")
    return temporal


def escribe_json(p, datos):
    prepara_json(p, datos).replace(p)


def carpeta(raiz, clip):
    if not clip or clip in (".", "..") or any(c in clip for c in "/\\:\0"):
        raise ValueError("Identificador de clip inválido")
    # Evitar directorios planos con cientos de miles de entradas en Drive.
    return raiz / "clips" / hashlib.sha256(clip.encode()).hexdigest()[:2] / clip


def archivo(d, clave):
    ext = "npz" if clave in NPZ else "csv"
    return d / f"{clave}_{d.name}.{ext}"


def local(clip, clave):
    base = RU.PISTA if clave in SALIDAS["eventos"] else RU.TRABAJO
    return base / archivo(Path(clip), clave).name


def leer(d):
    try:
        datos = json.loads((d / "estado.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if (not isinstance(datos, dict) or datos.get("version") != VERSION
            or datos.get("clip") != d.name or not isinstance(datos.get("etapas"), dict)):
        return {}
    return datos


def integro(d, etapa, info, verificar=True):
    if not isinstance(info, dict) or not isinstance(info.get("archivos"), dict):
        return False
    if info.get("revision", 1) != REVISION.get(etapa, 1):
        return False
    salidas = info["archivos"]
    esperadas = set(SALIDAS[etapa])
    if etapa == "eventos" and info.get("resultado") == "sin_eventos":
        return not salidas
    if etapa == "pista" and info.get("resultado") == "sin_calibracion":
        esperadas = {"zona"}
    elif etapa == "pista" and info.get("resultado") == "sin_metros":
        esperadas = set(SALIDAS["pista"])
    elif info.get("resultado") != "ok":
        return False
    if set(salidas) != esperadas:
        return False
    for clave, huella in salidas.items():
        p = archivo(d, clave)
        if not p.is_file() or p.stat().st_size == 0 or (verificar and sha256(p) != huella):
            return False
    return True


def completas(d, datos, verificar=True):
    """Solo se puede continuar desde un prefijo completo con todos sus artefactos."""
    for i, etapa in enumerate(ETAPAS):
        if not integro(d, etapa, datos.get("etapas", {}).get(etapa), verificar):
            return i
    return len(ETAPAS)


def directorios(raiz):
    yield from sorted(p.parent for p in (raiz / "clips").glob("*/*/estado.json"))


def estado(raiz, verificar=False):
    cuenta = Counter()
    pistas = Counter()
    for d in directorios(raiz):
        datos = leer(d)
        n = completas(d, datos, verificar)
        if n > ETAPAS.index("pista"):
            pistas[datos["etapas"]["pista"]["resultado"]] += 1
        if necesita_actualizar(datos, n):
            cuenta["por_actualizar"] += 1
            print(d.name, "nueva revisión desde", ETAPAS[n])
        elif not datos or n < len(datos["etapas"]):
            cuenta["dañados"] += 1
            print(d.name, "requiere repetir desde", ETAPAS[n] if n < len(ETAPAS) else "inicio")
        elif datos.get("error"):
            cuenta["errores"] += 1
            print(d.name, datos["error"])
        elif n == len(ETAPAS):
            cuenta["completos"] += 1
        else:
            cuenta["pendientes"] += 1
    print("Clips:", sum(cuenta.values()), dict(cuenta))
    if pistas:
        print("Pista:", dict(pistas))
    return int(cuenta["errores"] + cuenta["dañados"] > 0)


def necesita_actualizar(datos, n):
    if n == len(ETAPAS):
        return False
    etapa = ETAPAS[n]
    info = datos.get("etapas", {}).get(etapa)
    return isinstance(info, dict) and info.get("revision", 1) != REVISION.get(etapa, 1)


def seleccion(args):
    if args.video:
        p = args.video.expanduser().resolve()
        if not p.is_file() or p.suffix.lower() != ".mp4":
            raise SystemExit("Se necesita un archivo MP4 local")
        # Un MP4 del usuario nunca hereda las etiquetas de un homónimo del catálogo.
        yield "local-" + sha256(p)[:24], None, p
        return

    import catalogo
    df = catalogo.manifiesto()
    df = df.loc[(df.weapon == "foil") & (df.status == "valid")].set_index("clip_id")
    if args.clips or args.conjunto == "demo":
        ids = list(dict.fromkeys(args.clips or DEMO))
        faltan = [c for c in ids if c not in df.index]
        if faltan:
            raise SystemExit(f"Fuera del catálogo válido de florete: {faltan[:5]}")
    else:
        if args.conjunto == "anotados":
            df = df.loc[df.initiated != ""]
        if args.conjunto == "dos-luces":
            # Prioriza las candidatas ya conocidas. La campaña vuelve a comprobar cada luz.
            from modelo_florete import historico
            ids = sorted(f.clip for f in historico(df, Counter()))
        else:
            ids = sorted(df.index)
        random.Random(20260922).shuffle(ids)
    for clip in ids:
        yield clip, df.at[clip, "torneo"], None


def preparar_video(clip, torneo, propio, descargar, original):
    import lotes
    RU.DESCARGAS.mkdir(parents=True, exist_ok=True)
    if propio:
        video = RU.DESCARGAS / f"{clip}.mp4"
        shutil.copyfile(propio, video)
    else:
        video = original
    if not video and descargar:
        for intento in range(3):
            video, motivo = lotes.descarga(clip, torneo, RU.DESCARGAS)
            if video and lotes.legible(video):
                break
            if video:
                Path(video).unlink(missing_ok=True)
                video, motivo = None, "MP4 ilegible"
            if "404" in motivo or intento == 2:
                raise OSError(motivo)
            time.sleep(2 ** intento)
    if not video:
        raise FileNotFoundError(f"Falta {clip}.mp4. Usa --videos o --descargar")
    if not lotes.legible(video):
        raise OSError("El archivo MP4 local es ilegible")
    return Path(video)


@lru_cache(maxsize=1)
def detectores():
    import video_revision
    return video_revision.carga_detectores()


@lru_cache(maxsize=1)
def pose():
    import video_revision
    return video_revision.carga_pose()


def ejecutar(etapa, clip, ctx):
    if etapa == "pareja":
        import extrae_pareja
        import video_revision
        yolo, redeteccion = detectores()
        video_revision._fase1_uno(clip, yolo, extrae_pareja, {clip: ctx["video"]}, redeteccion)
        with np.load(local(clip, "revision")) as z:
            fps = float(z["fps"])
            if not np.isfinite(fps) or fps <= 0 or int(z["T"]) < 1:
                raise ValueError("Vídeo sin cadencia o cuadros válidos")
    elif etapa == "poses":
        import torch
        import video_revision
        video_revision._fase2_uno(clip, *pose(), torch, False, ruta_video=ctx["video"])
    elif etapa == "luces":
        import pipeline
        import evidencia_florete
        pipeline._luces(clip, ctx)
        evidencia_florete.extraer(ctx["video"], local(clip, "poses"), local(clip, "lights"),
                                  local(clip, "movimiento"))
    elif etapa == "pista":
        import zona_tocado
        import scouting_v2
        zona_tocado.corre(clip, {**ctx, "pista_completa": True})
        if not local(clip, "pista_h").is_file():
            return "sin_calibracion", ("zona",)
        resumen = scouting_v2.corre(clip)
        if resumen["motivo"] != "ok":
            raise RuntimeError(resumen["motivo"])
        if not resumen["n_ambos_medidos"]:
            return "sin_metros", SALIDAS[etapa]
    elif etapa == "eventos":
        import eventos_campana
        if eventos_campana.procesa(clip) is None:
            return "sin_eventos", ()
    return "ok", SALIDAS[etapa]


def publicar(d, claves):
    huellas = {}
    for clave in claves:
        origen = local(d.name, clave)
        if not origen.stat().st_size:
            raise ValueError(f"{clave} sin datos")
        p = archivo(d, clave)
        tmp = p.with_name(p.name + ".part")
        shutil.copyfile(origen, tmp)
        huellas[clave] = sha256(origen)
        if sha256(tmp) != huellas[clave]:
            raise OSError(f"Copia incompleta de {clave}")
        tmp.replace(p)
    return huellas


def limpiar_temporal(clip):
    # Exclusivamente el temporal aislado que creó la CLI. Los originales viven fuera.
    for claves in SALIDAS.values():
        for clave in claves:
            local(clip, clave).unlink(missing_ok=True)
    (RU.TRABAJO / f"det_{clip}.pkl").unlink(missing_ok=True)
    (RU.DESCARGAS / f"{clip}.mp4").unlink(missing_ok=True)


def conservar_video(video, destino, huella):
    destino.parent.mkdir(parents=True, exist_ok=True)
    copia = destino.with_suffix(".mp4.part")
    shutil.copyfile(video, copia)
    if sha256(copia) != huella:
        raise OSError("Copia incompleta del MP4")
    copia.replace(destino)


def procesar(d, torneo, propio, args):
    clip = d.name
    datos = leer(d)
    fin = ETAPAS.index(args.hasta) + 1
    etapa = "video"
    try:
        inicio = completas(d, datos)
        original = propio or RU.video(clip)
        destino = args.trabajo / "videos" / f"{clip}.mp4"
        if original and datos.get("sha256_video") != sha256(Path(original)):
            inicio = 0
        elif (original and not propio and args.descargar and not args.videos
              and Path(original) == destino and not inicio
              and str(datos.get("error")).startswith("pareja · OSError: Vídeo truncado")):
            # Una versión anterior conservaba la descarga antes de decodificarla.
            # Apartar solo esa misma copia, nunca un original externo o sustituido.
            destino.replace(destino.with_suffix(f".mp4.{datos['sha256_video']}.truncado"))
            original = None
        if inicio >= fin:
            return "omitidos"
        # Un corte al escribir los eventos solo requiere los datos de las etapas previas.
        if inicio == ETAPAS.index("eventos") and datos.get("sha256_video"):
            video = None
            huella = datos["sha256_video"]
        else:
            video = preparar_video(clip, torneo, propio, args.descargar, original)
            huella = sha256(video)
        if datos.get("sha256_video") != huella:
            inicio = 0
        guardar = video is not None and not propio and video.parent == RU.DESCARGAS and args.conservar_videos
        if guardar and inicio:
            conservar_video(video, destino, huella)
        anteriores = {k: datos["etapas"][k] for k in ETAPAS[:inicio]}
        datos = {"clip": clip, "version": VERSION, "torneo": torneo, "sha256_video": huella,
                 "fuente": "propio" if propio else "catalogo", "etapas": anteriores}
        escribe_json(d / "estado.json", datos)
        for info in anteriores.values():
            for clave in info["archivos"]:
                shutil.copyfile(archivo(d, clave), local(clip, clave))
        ctx = {"video": str(video) if video else None, "torneo": torneo}
        dispositivo = RU.dispositivo()
        for etapa in ETAPAS[inicio:fin]:
            if (args.trabajo / "PARAR").exists():
                return "pausados"
            print(f"{clip} · {etapa}", flush=True)
            t = time.monotonic()
            resultado, claves = ejecutar(etapa, clip, ctx)
            if guardar and etapa == "pareja":
                conservar_video(video, destino, huella)
            datos["etapas"][etapa] = {
                "archivos": publicar(d, claves), "resultado": resultado,
                "revision": REVISION.get(etapa, 1),
                "segundos": round(time.monotonic() - t, 2), "device": dispositivo,
                "versiones": entorno(),
            }
            escribe_json(d / "estado.json", datos)
        return "procesados"
    except Exception as exc:
        if not datos:
            datos = {"clip": clip, "version": VERSION, "etapas": {}}
        datos["error"] = f"{etapa} · {type(exc).__name__}: {str(exc)[:240]}"
        escribe_json(d / "estado.json", datos)
        print(clip, datos["error"], file=sys.stderr, flush=True)
        return "errores"
    finally:
        limpiar_temporal(clip)


def pendientes(args):
    # Con un cupo pequeño un MP4 roto al principio del catálogo no debe monopolizar
    # cada sesión. Intenta primero los demás y vuelve a los fallidos al final.
    fallidos = []
    for item in seleccion(args):
        if (args.trabajo / "PARAR").exists():
            print("Pausa solicitada. Quita PARAR para continuar.")
            return
        if args.max_nuevos:
            d = carpeta(args.trabajo, item[0])
            if leer(d).get("error"):
                # Cada intento publica un estado nuevo. Reintentar primero el más antiguo
                # evita que los mismos errores consuman siempre el cupo de la sesión.
                fallidos.append(((d / "estado.json").stat().st_mtime_ns, item))
                continue
        yield item
    for _, item in sorted(fallidos, key=lambda fallo: fallo[0]):
        yield item


def extraer(args):
    RU.dispositivo()  # falla una vez al arrancar si se pidió CUDA en una CPU
    predictor = None
    if args.modelo:
        if ETAPAS.index(args.hasta) < ETAPAS.index("luces"):
            raise SystemExit("--modelo requiere completar al menos la etapa luces")
        import evidencia_florete
        import modelo_florete
        predictor = modelo_florete.cargar(args.trabajo, args.modelo)
    RU.PISTA.mkdir(exist_ok=True, parents=True)
    cuenta = Counter()
    for clip, torneo, propio in pendientes(args):
        if (args.trabajo / "PARAR").exists():
            print("Pausa solicitada. Quita PARAR para continuar.")
            break
        d = carpeta(args.trabajo, clip)
        d.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(d / "sesion.lock"), timeout=0):
                estado_clip = procesar(d, torneo, propio, args)
                cuenta[estado_clip] += 1
                if predictor and estado_clip in ("procesados", "omitidos"):
                    e = evidencia_florete.cargar(archivo(d, "movimiento"))
                    print(clip, e["lectura"], modelo_florete.estimar(e, predictor), flush=True)
        except Timeout:
            cuenta["en_otro_proceso"] += 1
        if args.max_nuevos and cuenta["procesados"] + cuenta["errores"] >= args.max_nuevos:
            break
    print("Clips:", dict(cuenta), flush=True)
    return int(cuenta["errores"] > 0)
