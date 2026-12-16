"""Punto de entrada de FencingLy para fragmentos de florete en Colab y en local."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path[:0] = [str(RAIZ / d) for d in (
    "01_extraccion", "01_extraccion/codigo", "02_validacion/herramienta")]


def positivo(texto):
    valor = int(texto)
    if valor < 1:
        raise argparse.ArgumentTypeError("usa un entero positivo")
    return valor


def nombre(texto):
    if not texto or any(not (c.isalnum() or c in "-_") for c in texto):
        raise argparse.ArgumentTypeError("usa letras, números, guiones o guiones bajos")
    return texto


def argumentos():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trabajo", type=Path, default=RAIZ / "workspace",
                   help="carpeta persistente de la campaña, por ejemplo en Drive")
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    comandos = p.add_subparsers(dest="accion", required=True)
    comandos.add_parser("comprobar", help="comprobar dependencias, dispositivo y almacenamiento")
    estado = comandos.add_parser("estado", help="resumen de los puntos de control")
    estado.add_argument("--verificar", action="store_true", help="recalcular los SHA-256")
    extrae = comandos.add_parser("extraer", help="procesar clips y reanudar desde la última etapa íntegra")
    seleccion = extrae.add_mutually_exclusive_group()
    seleccion.add_argument("--clips", nargs="+", help="identificadores del catálogo de florete")
    seleccion.add_argument("--conjunto", choices=("demo", "anotados", "dos-luces", "florete"), default="demo")
    seleccion.add_argument("--video", type=Path, help="MP4 propio de florete, sin etiquetas del catálogo")
    extrae.add_argument("--videos", type=Path, help="raíz de los MP4 del catálogo ya descargados")
    extrae.add_argument("--descargar", action="store_true", help="descargar los MP4 que falten al temporal")
    extrae.add_argument("--conservar-videos", action="store_true",
                        help="guardar los MP4 de las nuevas descargas en trabajo/videos para revisarlos")
    extrae.add_argument("--max-nuevos", type=positivo, help="máximo de clips pendientes por sesión")
    extrae.add_argument("--modelo", type=nombre, help="mostrar la estimación por fragmento al procesar")
    extrae.add_argument("--hasta", choices=("pareja", "poses", "luces", "pista", "eventos"),
                        default="eventos", help="parar tras esta etapa de cada clip")
    entrena = comandos.add_parser("entrenar", help="entrenar o reanudar la predicción experimental")
    entrena.add_argument("--tipo", choices=("ventana", "serie"), required=True,
                         help="500 ms históricos o secuencias de poses extraídas")
    entrena.add_argument("--epocas", type=positivo, default=30, help="total objetivo, incluidas las ya hechas")
    entrena.add_argument("--nombre", type=nombre, help="directorio del modelo dentro de la campaña")
    entrena.add_argument("--revisiones", type=Path,
                         help="JSON de revisiones del visor para entrenar prioridad con --tipo serie")
    informe = comandos.add_parser("exportar", help="generar perfiles CSV y el informe del visor web")
    informe.add_argument("--fuente", choices=("campana", "historico", "catalogo"), default="campana")
    informe.add_argument("--modelo", type=nombre, help="estimar el objetivo del modelo entrenado")
    informe.add_argument("--torneo", help="limitar el informe a un torneo")
    informe.add_argument("--tirador", help="limitar el informe a los duelos de un nombre del catálogo")
    informe.add_argument("--max-detalles", type=positivo, default=250,
                         help="máximo de trayectorias del visor, sin limitar las estadísticas")
    return p.parse_args()


def comprobar(raiz):
    import cv2
    import filelock
    import numpy
    import pandas
    import scipy
    import torch
    import transformers
    import ultralytics
    from transformers import Sapiens2ForPoseEstimation, Sapiens2ImageProcessor  # noqa: F401

    import rutas
    import catalogo
    import grafica_pista
    import luces
    import zona_tocado
    import scouting_v2
    import video_revision

    for modulo in (torch, ultralytics, transformers, cv2, numpy, pandas, scipy, filelock):
        print(modulo.__name__, modulo.__version__)
    print("Dispositivo:", rutas.dispositivo())
    if rutas.dispositivo() == "cuda":
        print(torch.cuda.get_device_name())
    with tempfile.TemporaryDirectory(dir=raiz) as tmp:
        prueba = Path(tmp) / "prueba"
        with filelock.FileLock(str(prueba) + ".lock", timeout=0):
            prueba.write_bytes(b"ok")
            prueba.replace(prueba.with_suffix(".ok"))
    print("Carpeta de trabajo:", raiz)
    print("Catálogo:", len(catalogo.manifiesto()), "clips")
    print("YOLO:", rutas.pesos_yolo())
    print("Sapiens:", rutas.hf_modelo("sapiens2-pose-0.4b"))


def main():
    args = argumentos()
    args.trabajo = args.trabajo.expanduser().resolve()
    args.trabajo.mkdir(parents=True, exist_ok=True)
    # Los módulos históricos leen sus rutas al importarse. Cada proceso usa un temporal
    # aislado y solo publica los resultados completos en la carpeta persistente.
    with tempfile.TemporaryDirectory(prefix="fencingly-") as tmp:
        ruta = Path(tmp)
        videos = getattr(args, "videos", None) or args.trabajo / "videos"
        os.environ.update(
            FENCINGLY_TRABAJO=tmp, FENCINGLY_PISTA=str(ruta / "pista"),
            FENCINGLY_VIDEOS=str(videos.expanduser().resolve()),
            FENCINGLY_DESCARGAS=str(ruta / "videos"), SCRATCH=str(ruta / "scratch"),
            FENCINGLY_DEVICE=args.device, FENCINGLY_GUARDA_H="1", FENCINGLY_PISTA_REVISION="1",
            FENCINGLY_SCOUT_VELOCIDAD="simultanea",
        )
        if args.accion == "comprobar":
            return comprobar(args.trabajo)
        if args.accion == "entrenar":
            import modelo_florete
            return modelo_florete.entrenar(args)
        if args.accion == "exportar":
            import informe_campana
            return informe_campana.exportar(args)
        import campana
        if args.accion == "estado":
            return campana.estado(args.trabajo, args.verificar)
        return campana.extraer(args)


if __name__ == "__main__":
    raise SystemExit(main())
