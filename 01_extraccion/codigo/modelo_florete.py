"""Clasificación experimental de fragmentos con dos luces de color.

Entrena con ventanas cinemáticas históricas o con las secuencias de la campaña.
El catálogo supervisa el resultado. La prioridad requiere revisiones independientes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F

import campana
import catalogo
import evidencia_florete as EV
import rutas as RU

VERSION = 1
LADOS = ("left", "right")
INICIO = ("fotl", "fotr", "neither")
SIN_ETIQUETA = -100
UMBRAL = 0.70
SEMILLA = 20260922


@dataclass
class Ejemplo:
    clip: str
    torneo: str
    x: np.ndarray
    lado: int
    inicio: int


def particion(torneo):
    """Un torneo mantiene su grupo al añadir clips, cambiar la semilla o reiniciar."""
    grupo = int(hashlib.sha256(torneo.encode()).hexdigest()[:8], 16) % 5
    return {0: "prueba", 1: "validacion"}.get(grupo, "entrenamiento")


def historico(man, excluidos):
    """F15 contiene movimiento agregado en los últimos 500 ms, nunca poses por cuadro."""
    import pandas as pd
    df = pd.read_csv(RU.MUESTRAS / "luces/una_luz_y_contraataque.csv")
    if df["clip"].duplicated().any():
        raise ValueError("Clips duplicados en F15")
    for columna in ("roja", "verde", "blanca", "label_ok"):
        if not pd.api.types.is_bool_dtype(df[columna]):
            raise ValueError(f"Indicadores no booleanos en F15: {columna}")
    for r in df.itertuples(index=False):
        if not (r.n_color == 2 and r.roja and r.verde and not r.blanca and r.label_ok):
            excluidos["sin_dos_luces_validas"] += 1
            continue
        if r.clip not in man.index:
            excluidos["fuera_catalogo"] += 1
            continue
        m = man.loc[r.clip]
        v = np.array([r.v_acerca_izq, r.v_acerca_der])
        primero = "same_frame" if r.dt_ms == 0 else "left" if r.dt_ms > 0 else "right"
        if (m.torneo != r.sede or m.touch not in LADOS or m.touch != r.touch
                or not np.isfinite(v).all() or not 0.8 <= r.cobertura <= 1
                or r.first_light != primero or not abs(r.dt_ms) <= 1000 * EV.MAX_DESFASE_S):
            excluidos["inconsistente_o_incompleto"] += 1
            continue
        yield Ejemplo(r.clip, m.torneo, EV.ventana(v, r.dt_ms / 1000), LADOS.index(m.touch),
                      INICIO.index(m.initiated) if m.initiated in INICIO else SIN_ETIQUETA)


def leer_revisiones(ruta):
    """Etiquetas explícitas por vídeo. Una revisión dudosa nunca hereda el punto."""
    with ruta.open(encoding="utf-8-sig") as f:
        datos = json.load(f)
    if (not isinstance(datos, dict) or datos.get("formato") != "fencingly.revisiones/1"
            or datos.get("arma") != "foil" or not isinstance(datos.get("revisiones"), list)):
        raise ValueError("Se necesita un archivo de revisiones de florete del visor")
    revisiones = {}
    videos = set()
    for r in datos["revisiones"]:
        if (not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]
                or not isinstance(r.get("sha256_video"), str) or len(r["sha256_video"]) != 64
                or not isinstance(r.get("torneo"), str) or not r["torneo"].strip()
                or type(r.get("ancla")) is not int or r["ancla"] < 1
                or any(k not in r or r[k] not in (*LADOS, "neither", None)
                       for k in ("inicio", "prioridad"))):
            raise ValueError("Revisión incompleta o con valores incompatibles")
        if r["id"] in revisiones or r["sha256_video"] in videos:
            raise ValueError(f"Revisión o vídeo duplicado en {r['id']}")
        videos.add(r["sha256_video"])
        revisiones[r["id"]] = r
    if not revisiones:
        raise ValueError("El archivo de revisiones está vacío")
    return revisiones


def etiqueta_revision(r, datos, evidencia):
    if (r["sha256_video"] != datos["sha256_video"] or r["ancla"] != evidencia["ancla"]
            or (datos.get("torneo") and datos["torneo"] != r["torneo"])):
        raise ValueError(f"Vídeo, torneo o ancla distintos en la revisión de {r['id']}")
    inicio = (*LADOS, "neither").index(r["inicio"]) if r["inicio"] else SIN_ETIQUETA
    prioridad = SIN_ETIQUETA
    if evidencia["lectura"] == "dos" and r["prioridad"] in LADOS:
        prioridad = LADOS.index(r["prioridad"])
    return r["torneo"].strip().casefold(), prioridad, inicio


def secuencias(raiz, man, excluidos, revisiones=None):
    pendientes = set(revisiones or {})
    for d in campana.directorios(raiz):
        if revisiones is not None and d.name not in revisiones:
            continue
        pendientes.discard(d.name)
        with FileLock(str(d / "sesion.lock"), timeout=30):
            datos = campana.leer(d)
            if revisiones is None and (datos.get("fuente") != "catalogo" or d.name not in man.index):
                excluidos["sin_catalogo"] += 1
                continue
            if campana.completas(d, datos) <= campana.ETAPAS.index("luces"):
                excluidos["sin_movimiento"] += 1
                continue
            e = EV.cargar(campana.archivo(d, "movimiento"))
        if revisiones is not None:
            torneo, lado, inicio = etiqueta_revision(revisiones[d.name], datos, e)
        else:
            m = man.loc[d.name]
            torneo = m.torneo
            lado = LADOS.index(m.touch) if e["lectura"] == "dos" and m.touch in LADOS else SIN_ETIQUETA
            inicio = INICIO.index(m.initiated) if m.initiated in INICIO else SIN_ETIQUETA
        if not e["apta_serie"]:
            excluidos["cobertura_insuficiente"] += 1
            continue
        if lado == inicio == SIN_ETIQUETA:
            excluidos["sin_etiqueta_aplicable"] += 1
            continue
        yield Ejemplo(d.name, torneo, e["serie"], lado, inicio)
    if pendientes:
        raise ValueError(f"Revisiones de otra campaña o sin extraer: {sorted(pendientes)[:3]}")


def ejemplos(raiz, tipo, revisiones=None):
    excluidos = Counter()
    if revisiones is not None:
        if tipo != "serie":
            raise ValueError("--revisiones requiere --tipo serie")
        filas = secuencias(raiz, None, excluidos, leer_revisiones(revisiones))
        return sorted(filas, key=lambda r: r.clip), dict(excluidos)
    man = catalogo.manifiesto()
    man = man.loc[(man.weapon == "foil") & (man.status == "valid") & (man.torneo != "")]
    man = man.set_index("clip_id", verify_integrity=True)
    filas = historico(man, excluidos) if tipo == "ventana" else secuencias(raiz, man, excluidos)
    return sorted(filas, key=lambda r: r.clip), dict(excluidos)


class Modelo(nn.Module):
    """Mismos pesos para ambos órdenes. Intercambiar personas permuta los logits."""

    def __init__(self, tipo):
        super().__init__()
        self.tipo = tipo
        if tipo == "ventana":
            self.punto = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
        else:
            capas = []
            canales = 2 * len(EV.CANALES)
            for dilatacion in (1, 2, 4, 8):
                capas.extend([nn.Conv1d(canales, 32, 3, padding=dilatacion, dilation=dilatacion),
                              nn.GELU()])
                canales = 32
            self.temporal = nn.Sequential(*capas)
            self.punto = nn.Linear(64, 1)
            self.inicia = nn.Linear(64, 1)
            self.neutro = nn.Linear(64, 1)

    def forward(self, x):
        par = torch.cat((x, x.flip(1)), dim=-1)
        if self.tipo == "ventana":
            return self.punto(par).squeeze(-1), None
        # Un mismo orden temporal, codificado una vez desde cada lado.
        h = self.temporal(par.flatten(0, 1).transpose(1, 2))
        ambos = x[..., -1].amin(1).repeat_interleave(2, dim=0).unsqueeze(1)
        h = h * ambos
        total = h.sum(-1) / ambos.sum(-1).clamp_min(1)
        final = h[..., -12:].sum(-1) / ambos[..., -12:].sum(-1).clamp_min(1)
        z = torch.cat((total, final), dim=-1).reshape(-1, 2, 64)
        inicio = torch.cat((self.inicia(z).squeeze(-1), self.neutro(z.mean(1))), 1)
        return self.punto(z).squeeze(-1), inicio


def huella(filas, tipo, objetivo="punto"):
    h = hashlib.sha256(f"{VERSION}/{tipo}/{SEMILLA}".encode())
    if objetivo != "punto":
        h.update(objetivo.encode())
    for f in filas:
        h.update(json.dumps([f.clip, f.torneo, f.lado, f.inicio]).encode())
        h.update(f.x.astype("<f4").tobytes())
    return h.hexdigest()


def grupos(filas):
    indices = {k: [] for k in ("entrenamiento", "validacion", "prueba")}
    for i, f in enumerate(filas):
        indices[particion(f.torneo)].append(i)
    return indices


def reparto(filas, indices, campo):
    salida = {}
    for g, ids in indices.items():
        salida[g] = {
            "torneos": sorted({filas[i].torneo for i in ids}),
            "clips": len(ids),
            campo: sum(filas[i].lado >= 0 for i in ids),
            "inicios": sum(filas[i].inicio >= 0 for i in ids),
        }
    return salida


def paso(modelo, x, y, inicio, indices, optimizador, epoca):
    modelo.train()
    generador = torch.Generator().manual_seed(SEMILLA + epoca)
    orden = torch.randperm(len(indices), generator=generador)
    for trozo in orden.split(64):
        j = [indices[i] for i in trozo.tolist()]
        optimizador.zero_grad(set_to_none=True)
        logits, aux = modelo(x[j])
        perdidas = []
        if (y[j] >= 0).any():
            perdidas.append(F.cross_entropy(logits, y[j]))
        if aux is not None and (inicio[j] >= 0).any():
            perdidas.append(0.4 * F.cross_entropy(aux, inicio[j]))
        if not perdidas:
            continue
        sum(perdidas).backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizador.step()


def calibrar(logits, y):
    # La temperatura solo se ajusta en validación, nunca con el torneo de prueba.
    opciones = (0.5, 0.75, 1., 1.25, 1.5, 2., 3., 4., 6., 8.)
    return min(opciones, key=lambda t: F.cross_entropy(logits / t, y).item())


def acierto(p, y):
    if not len(y):
        return None
    return float((p == y).double().mean())


def metricas(prob, y):
    maxima, p = prob.max(dim=1)
    acepta = maxima >= UMBRAL
    matriz = torch.bincount(2 * y + p, minlength=4).reshape(2, 2)
    f1 = 2 * matriz.diag() / (matriz.sum(0) + matriz.sum(1)).clamp_min(1)
    return {
        "n": len(y), "aciertos": int((p == y).sum()),
        "acierto": acierto(p, y), "macro_f1": float(f1.mean()),
        "matriz": matriz.tolist(), "brier": float(((prob[:, 1] - y) ** 2).mean()),
        "aceptados": int(acepta.sum()), "cobertura": float(acepta.double().mean()),
        "aciertos_aceptados": int(((p == y) & acepta).sum()),
        "acierto_aceptados": acierto(p[acepta], y[acepta]),
    }


def habilitado(validacion):
    """Requiere soporte y límite inferior de Wilson por encima del azar en validación."""
    n = validacion["aceptados"]
    if n < 30:
        return False
    p = validacion["acierto_aceptados"]
    z = 1.96
    inferior = (p + z*z / (2*n) - z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    return inferior > 0.5


def salidas(modelo, x, indices, cabeza=0, espejo=False):
    """Mantiene acotada la memoria también al evaluar decenas de miles de secuencias."""
    lotes = []
    for i in range(0, len(indices), 256):
        lote = x[indices[i:i + 256]]
        lotes.append(modelo(lote.flip(1) if espejo else lote)[cabeza])
    return torch.cat(lotes)


@torch.no_grad()
def evaluar(modelo, x, y, inicio, indices, filas, objetivo):
    modelo.eval()
    val = [i for i in indices["validacion"] if filas[i].lado >= 0]
    test = [i for i in indices["prueba"] if filas[i].lado >= 0]
    logval = salidas(modelo, x, val)
    temperatura = calibrar(logval, y[val])
    validacion = metricas((logval / temperatura).softmax(-1), y[val])
    prueba = (salidas(modelo, x, test) / temperatura).softmax(-1)
    m = metricas(prueba, y[test])
    por_torneo = {}
    for pos, i in enumerate(test):
        por_torneo.setdefault(filas[i].torneo, []).append(pos)
    etiquetas = y[test]
    m["por_torneo"] = {t: metricas(prueba[pos], etiquetas[pos]) for t, pos in por_torneo.items()}
    train = y[indices["entrenamiento"]]
    mayoritaria = train[train >= 0].bincount(minlength=2).argmax()
    m["base_mayoritaria"] = acierto(mayoritaria, y[test])
    an = (inicio[test] == 0) | (inicio[test] == 1)
    base_inicio = "gana_quien_inicia" if objetivo == "punto" else "prioridad_de_quien_inicia"
    m["inicio_anotado"] = {
        "n": int(an.sum()), base_inicio: acierto(inicio[test][an], y[test][an]),
        "modelo_mismos_clips": acierto(prueba.argmax(1)[an], y[test][an]),
    }
    ini_test = [i for i in indices["prueba"] if filas[i].inicio >= 0]
    if modelo.tipo == "serie" and ini_test and any(filas[i].inicio >= 0 for i in indices["entrenamiento"]):
        ini_pred = salidas(modelo, x, ini_test, cabeza=1).argmax(1)
        m["prediccion_inicio"] = {"n": len(ini_test), "acierto": acierto(ini_pred, inicio[ini_test])}
    espejo = (salidas(modelo, x, test, espejo=True) / temperatura).softmax(-1).flip(1)
    return {"temperatura": temperatura, "umbral": UMBRAL, "validacion": validacion, "prueba": m,
            "habilitado": habilitado(validacion),
            "error_espejo_max": float((espejo - prueba).abs().max())}


def guardar(destino, contenido):
    tmp = destino.with_suffix(".part")
    torch.save(contenido, tmp)
    tmp.replace(destino)


def ajustar(filas, tipo, destino, epocas, excluidos, pausa=None, objetivo="punto"):
    indices = grupos(filas)
    campo = "puntos" if objetivo == "punto" else "prioridades"
    resumen = reparto(filas, indices, campo)
    print(json.dumps(resumen, ensure_ascii=False))
    if any(not r[campo] for r in resumen.values()) or len({
        filas[i].lado for i in indices["entrenamiento"] if filas[i].lado >= 0
    }) != 2:
        raise ValueError("Faltan ejemplos de dos luces por torneo o un lado en entrenamiento. "
                         "Amplía la campaña de florete y vuelve a ejecutar.")
    dispositivo = RU.dispositivo()
    torch.manual_seed(SEMILLA)
    modelo = Modelo(tipo).to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.003)
    firma = huella(filas, tipo, objetivo)
    checkpoint = destino / "checkpoint.pt"
    mejor, arranque, elegida = math.inf, 0, 0
    if checkpoint.exists():
        anterior = torch.load(checkpoint, weights_only=True, map_location=dispositivo)
        if anterior["huella"] != firma:
            raise ValueError("El conjunto o la receta ha cambiado. Elige otro --nombre para el modelo.")
        arranque = anterior["epoca"]
        modelo.load_state_dict(anterior["actual"])
        optimizador.load_state_dict(anterior["optimizador"])
        mejor, elegida, pesos = anterior["perdida"], anterior["elegida"], anterior["mejor"]
        print(f"Checkpoint en la época {arranque}", flush=True)
    x = torch.tensor(np.stack([f.x for f in filas]), device=dispositivo)
    y = torch.tensor([f.lado for f in filas], device=dispositivo)
    inicio = torch.tensor([f.inicio for f in filas], device=dispositivo)
    val = [i for i in indices["validacion"] if filas[i].lado >= 0]
    for epoca in range(arranque + 1, epocas + 1):
        if pausa is not None and pausa.exists():
            print(f"Pausa solicitada antes de la época {epoca}. Quita PARAR para continuar.")
            return None
        paso(modelo, x, y, inicio, indices["entrenamiento"], optimizador, epoca)
        modelo.eval()
        with torch.no_grad():
            perdida = float(F.cross_entropy(salidas(modelo, x, val), y[val]))
        if not math.isfinite(perdida):
            raise ValueError("Pérdida de validación no finita")
        if perdida < mejor:
            mejor, elegida = perdida, epoca
            pesos = copy.deepcopy(modelo.state_dict())
        guardar(checkpoint, {"huella": firma, "epoca": epoca, "actual": modelo.state_dict(),
                             "optimizador": optimizador.state_dict(), "perdida": mejor,
                             "elegida": elegida, "mejor": pesos})
        print(f"Época {epoca} · pérdida de validación {perdida:.4f}", flush=True)
    modelo.load_state_dict(pesos)
    informe = {"version": VERSION, "tipo": tipo, "huella": firma, "semilla": SEMILLA,
               "epocas": max(arranque, epocas), "epoca_elegida": elegida,
               "objetivo": objetivo, "reparto": resumen, "excluidos": excluidos,
               **evaluar(modelo, x, y, inicio, indices, filas, objetivo)}
    guardar(destino / "modelo.pt", {"pesos": pesos, "informe": informe})
    campana.escribe_json(destino / "informe.json", informe)
    print(json.dumps(informe, ensure_ascii=False, indent=2))
    return informe


def entrenar(args):
    objetivo = "prioridad" if args.revisiones else "punto"
    destino = args.trabajo / "modelos" / (args.nombre or ("prioridad" if args.revisiones else args.tipo))
    destino.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    with FileLock(str(destino / "sesion.lock"), timeout=0):
        try:
            filas, excluidos = ejemplos(args.trabajo, args.tipo, args.revisiones)
            informe = ajustar(filas, args.tipo, destino, args.epocas, excluidos,
                              args.trabajo / "PARAR", objetivo)
            return 2 if informe is None else 0
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from exc


def cargar(raiz, nombre):
    """Carga el artefacto publicado, nunca los pesos a medio entrenar del checkpoint."""
    ruta = raiz / "modelos" / nombre / "modelo.pt"
    if not ruta.is_file():
        raise SystemExit(f"No existe el modelo {nombre}. Ejecuta entrenar primero.")
    paquete = torch.load(ruta, map_location="cpu", weights_only=True)
    inf = paquete["informe"]
    inf.setdefault("objetivo", "punto")
    if (inf.get("version") != VERSION or inf.get("tipo") not in ("ventana", "serie")
            or inf["objetivo"] not in ("punto", "prioridad")
            or (inf["objetivo"] == "prioridad" and inf["tipo"] != "serie")
            or inf.get("umbral") != UMBRAL or not 0 < inf["temperatura"] < math.inf
            or inf["habilitado"] != habilitado(inf["validacion"])):
        raise ValueError("Versión o calibración incompatible. Vuelve a entrenar el modelo.")
    modelo = Modelo(inf["tipo"])
    modelo.load_state_dict(paquete["pesos"])
    modelo.eval()
    return modelo, inf


@torch.inference_mode()
def estimar(evidencia, predictor=None):
    """Una sola luz se describe como señal, sin asignar un lado por orden o velocidad."""
    lectura = evidencia["lectura"]
    salida = {"lado": None, "confianza": None,
              "objetivo": predictor[1].get("objetivo", "punto") if predictor else None}
    if lectura != "dos":
        motivo = "una_luz" if lectura in LADOS else lectura
        return {**salida, "motivo": motivo}
    if predictor is None:
        return {**salida, "motivo": "sin_modelo"}
    modelo, informe = predictor
    if not informe["habilitado"]:
        return {**salida, "motivo": "validacion_insuficiente"}
    if not evidencia["apta_" + modelo.tipo]:
        return {**salida, "motivo": "movimiento_insuficiente"}
    x = torch.as_tensor(evidencia[modelo.tipo], dtype=torch.float32).unsqueeze(0)
    logits, _ = modelo(x)
    prob = (logits / informe["temperatura"]).softmax(-1)[0]
    if not torch.isfinite(prob).all():
        return {**salida, "motivo": "movimiento_insuficiente"}
    confianza, lado = prob.max(dim=0)
    salida["confianza"] = round(float(confianza), 6)
    if confianza < informe["umbral"]:
        return {**salida, "motivo": "baja_confianza"}
    return {**salida, "lado": LADOS[int(lado)], "motivo": "estimacion"}
