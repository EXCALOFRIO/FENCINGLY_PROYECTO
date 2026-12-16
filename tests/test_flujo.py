"""Regresiones pequeñas, sin red ni pesos externos. Ejecutar con unittest discover -s tests."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import fencingly  # añade los módulos del proyecto hasta en el lanzador de unittest
import campana as C
import evidencia_florete as E
import informe_campana as I
import modelo_florete as M
import rutas as R


class Recuperacion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.d = C.carpeta(self.raiz, "Vicuña")
        self.d.mkdir(parents=True)
        self.video = self.raiz / "prueba.mp4"
        self.video.write_bytes(b"video")
        self.args = SimpleNamespace(hasta="eventos", trabajo=self.raiz, descargar=False, conservar_videos=False)
        self.preparar = patch.object(C, "preparar_video", return_value=self.video)
        for mock in (
            patch.multiple(R, TRABAJO=self.raiz, PISTA=self.raiz, DESCARGAS=self.raiz / "videos"),
            patch.object(R, "dispositivo", return_value="cpu"),
            patch.object(R, "video", return_value=str(self.video)),
            self.preparar,
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def simula(self, etapa, clip, ctx):
        if etapa == "pista":
            C.local(clip, "zona").write_text("sin luz")
            return "sin_calibracion", ("zona",)
        if etapa == "eventos":
            return "sin_eventos", ()
        for clave in C.SALIDAS[etapa]:
            C.local(clip, clave).write_text(etapa)
        return "ok", C.SALIDAS[etapa]

    def corre(self):
        return C.procesar(self.d, "parisfoil2022", None, self.args)

    def test_corte_reanuda_sin_repetir_y_repara_corrupcion(self):
        def fallo(etapa, clip, ctx):
            if etapa == "luces":
                raise OSError("corte de prueba")
            return self.simula(etapa, clip, ctx)

        with patch.object(C, "ejecutar", side_effect=fallo):
            self.assertEqual(self.corre(), "errores")
        self.assertEqual(C.completas(self.d, C.leer(self.d)), 2)
        with patch.object(C, "ejecutar", side_effect=self.simula) as etapas:
            self.assertEqual(self.corre(), "procesados")
            self.assertEqual([c.args[0] for c in etapas.call_args_list], ["luces", "pista", "eventos"])
            self.assertEqual(self.corre(), "omitidos")
            self.assertEqual(etapas.call_count, 3)
            C.archivo(self.d, "poses").write_text("datos")
            self.assertEqual(self.corre(), "procesados")
            self.assertEqual(etapas.call_args_list[3].args[0], "poses")
            self.video.write_bytes(b"nuevo")
            self.assertEqual(self.corre(), "procesados")
            self.assertEqual(etapas.call_args_list[-5].args[0], "pareja")
        self.assertNotIn("error", C.leer(self.d))
        self.assertEqual(self.video.read_bytes(), b"nuevo")

    def test_pausa_conserva_lo_terminado(self):
        self.args.hasta = "pareja"
        with patch.object(C, "ejecutar", side_effect=self.simula):
            self.corre()
        self.args.hasta = "eventos"
        (self.raiz / "PARAR").touch()
        self.assertEqual(self.corre(), "pausados")
        self.assertEqual(C.completas(self.d, C.leer(self.d)), 1)

    def test_cupo_de_uno_vuelve_al_fallo_mas_antiguo(self):
        self.args.max_nuevos = 1
        self.args.modelo = None
        seleccion = [(clip, None, None) for clip in ("primero", "segundo")]
        for fecha, (clip, _, _) in enumerate(seleccion, 1):
            p = C.carpeta(self.raiz, clip) / "estado.json"
            C.escribe_json(p, dict(version=C.VERSION, clip=clip, error="fallo previo", etapas={}))
            os.utime(p, (fecha, fecha))

        def procesar(etapa, clip, ctx):
            if clip == "primero":
                raise OSError("sigue roto")
            return self.simula(etapa, clip, ctx)

        with patch.object(C, "seleccion", return_value=seleccion), patch.object(C, "ejecutar", side_effect=procesar):
            self.assertEqual(C.extraer(self.args), 1)
            self.assertEqual(C.extraer(self.args), 0)
        d = C.carpeta(self.raiz, "segundo")
        self.assertEqual(C.completas(d, C.leer(d)), len(C.ETAPAS))

    def test_nueva_calibracion_reutiliza_hasta_luces(self):
        with patch.object(C, "ejecutar", side_effect=self.simula) as etapas:
            self.corre()
            with patch.dict(C.REVISION, pista=C.REVISION["pista"] + 1):
                self.assertTrue(C.necesita_actualizar(C.leer(self.d), 3))
                self.assertEqual(self.corre(), "procesados")
                self.assertEqual([c.args[0] for c in etapas.call_args_list[5:]], ["pista", "eventos"])
                self.assertEqual(self.corre(), "omitidos")

    def test_solo_identificadores_simples(self):
        for clip in ("../video", "a\\b", "", ".."):
            with self.assertRaises(ValueError):
                C.carpeta(self.raiz, clip)

    def test_reanudar_en_eventos_sin_descarga(self):
        self.args.hasta = "pista"
        with patch.object(C, "ejecutar", side_effect=self.simula):
            self.assertEqual(self.corre(), "procesados")
            self.args.hasta = "eventos"
            with patch.object(R, "video", return_value=None), patch.object(C, "preparar_video") as prepara:
                self.assertEqual(self.corre(), "procesados")
                prepara.assert_not_called()

    def test_copia_de_revision_conserva_el_mp4_al_limpiar(self):
        R.DESCARGAS.mkdir()
        temporal = R.DESCARGAS / f"{self.d.name}.mp4"
        temporal.write_bytes(b"video")
        self.args.conservar_videos = True
        with patch.object(C, "ejecutar", side_effect=self.simula), patch.object(
                C, "preparar_video", return_value=temporal), patch.object(R, "DESCARGAS", temporal.parent):
            self.args.trabajo = self.raiz / "persistente"
            self.assertEqual(self.corre(), "procesados")
        self.assertFalse(temporal.exists())
        self.assertEqual((self.args.trabajo / "videos" / temporal.name).read_bytes(), b"video")

    def test_descarga_truncada_no_se_publica_y_se_recupera_la_anterior(self):
        temporal = self.raiz / "temporal" / f"{self.d.name}.mp4"
        temporal.parent.mkdir()
        destino = self.raiz / "videos" / temporal.name
        self.args.descargar = self.args.conservar_videos = True
        self.args.videos = None
        self.preparar.stop()
        descargas = iter((b"cortado", b"entero"))

        def descargar(*args):
            temporal.write_bytes(next(descargas))
            return str(temporal), "bajado"

        def extraer(etapa, clip, ctx):
            if etapa == "pareja" and Path(ctx["video"]).read_bytes() == b"cortado":
                raise OSError("Vídeo truncado, se leyeron 5 de 8 cuadros")
            return self.simula(etapa, clip, ctx)

        with (
            patch.object(R, "DESCARGAS", temporal.parent),
            patch.object(R, "video", side_effect=lambda clip: str(destino) if destino.exists() else None),
            patch("lotes.legible", return_value=True),
            patch("lotes.descarga", side_effect=descargar) as descarga,
            patch.object(C, "ejecutar", side_effect=extraer),
        ):
            self.assertEqual(self.corre(), "errores")
            self.assertFalse(destino.exists())
            # Simula una campaña anterior que ya conservó el vídeo defectuoso.
            destino.parent.mkdir(exist_ok=True)
            destino.write_bytes(b"cortado")
            self.assertEqual(self.corre(), "procesados")
            self.assertEqual(self.corre(), "omitidos")
            self.assertEqual(descarga.call_count, 2)
        self.assertEqual(destino.read_bytes(), b"entero")


class Planos(unittest.TestCase):
    def test_referencias_corporales_excluyen_los_cuadros_descartados(self):
        import cono_lib
        import eventos_campana as eventos
        import posicion

        n = 60
        mask = np.arange(n) >= 40
        cajas = np.tile([.1, .2, .2, .8], (n, 2, 1))
        cajas[~mask] = [.75, .2, .85, .8]
        r = dict(B=cajas, pres=np.ones((n, 2), bool), mask=mask, W=640, H=480, T=n)
        res = dict(_r=r, _Mk=np.tile(np.eye(3), (n, 1, 1)))
        poses = dict(KP=np.zeros((n, 2, 308, 2)), SC=np.zeros((n, 2, 308)),
                     origen=np.zeros((n, 2)))
        poses["KP"][:, 0, 0, 0] = np.arange(n)
        with patch.object(posicion, "MANO_ACCION", True), patch.object(
                cono_lib, "mano_armada", return_value=(None, {})) as referencia:
            eventos.eventos_por_tramo(res, None, 30, poses, None)
            self.assertEqual(referencia.call_count, 2)
            for llamada in referencia.call_args_list:
                kp, sc, b = llamada.args[:3]
                np.testing.assert_array_equal(b, cajas[mask])
                np.testing.assert_array_equal(kp, poses["KP"][mask])
                np.testing.assert_array_equal(sc, poses["SC"][mask])
                np.testing.assert_array_equal(llamada.kwargs["org"], poses["origen"][mask])
                np.testing.assert_array_equal(llamada.kwargs["mask"], mask[mask])

    def test_los_umbrales_del_clip_se_conservan_en_un_segundo_plano_corto(self):
        import cono_lib
        import eventos_campana as eventos
        import posicion

        n = 60
        cajas = np.tile([.1, .2, .2, .8], (n, 2, 1))
        r = dict(B=cajas, pres=np.ones((n, 2), bool), mask=np.ones(n, bool), W=640, H=480, T=n)
        res = dict(_r=r, _Mk=np.tile(np.eye(3), (n, 1, 1)))
        cortes = np.arange(n) == 40
        poses = dict(KP=np.zeros((n, 2, 308, 2)), SC=np.zeros((n, 2, 308)),
                     origen=np.zeros((n, 2)))
        # El segundo plano solo tiene 20 cuadros, con una extensión sostenida en 13.
        poses["SC"][:, 0, [5, 6, 9, 10, 21]] = 1.
        poses["KP"][:, 0, [9, 10], 1] = 50
        poses["KP"][:, 0, 21, 0] = 50
        poses["KP"][44:57, 0, 21, 0] = 75
        p1 = np.zeros((n, 2, 2))
        p1[:, 1, 0] = 3
        p2 = p1.copy()
        p2[:, :, 0] += .55
        p2[44:52, 0, 0] += np.arange(1, 9) * .04
        p2[52:, 0, 0] += .32
        ap = posicion.resumen_apoyos((p1 + p2) / 2, p1, p2, poses["origen"], r["mask"])
        with patch.object(cono_lib, "mano_armada", return_value=("A", {})):
            for pista in (None, ap):
                lista = eventos.eventos_por_tramo(res, pista, 30, poses, cortes)
                extensiones = [(e["inicio"], e["fin"]) for e in lista if e["tipo"] == "brazo"]
                self.assertEqual(extensiones, [(44, 56)])
                if pista is not None:
                    self.assertEqual([e["guardia_m"] for e in lista if e["tipo"] == "fondo"], [.55])
            # Un intervalo elevado a ambos lados del corte no puede unir dos segmentos cortos.
            poses["KP"][:, 0, 21, 0] = 50
            poses["KP"][38:42, 0, 21, 0] = 75
            self.assertEqual(eventos.eventos_por_tramo(res, None, 30, poses, cortes), [])

    def test_el_salto_de_camara_no_inicia_una_accion(self):
        import eventos_campana as eventos

        n = 60
        cajas = np.tile([.1, .2, .2, .8], (n, 2, 1))
        cajas[20:, :, [0, 2]] += .3
        pres = np.ones((n, 2), bool)
        pres[18] = False
        r = dict(B=cajas, pres=pres, mask=np.ones(n, bool), W=640, H=480, T=n)
        res = dict(_r=r, _Mk=np.tile(np.eye(3), (n, 1, 1)))
        poses = dict(KP=np.zeros((n, 2, 308, 2)), SC=np.zeros((n, 2, 308)),
                     origen=np.full((n, 2), -1))
        cortes = np.arange(n) == 20
        self.assertEqual(eventos.eventos_por_tramo(res, None, 30, poses, cortes), [])
        # Movimiento dentro del segundo plano. Los índices deben seguir referidos al MP4.
        cajas[36:44, :, [0, 2]] += np.arange(8)[:, None, None] * .02
        cajas[44:, :, [0, 2]] += .14
        accion, = eventos.eventos_por_tramo(res, None, 30, poses, cortes)
        self.assertEqual((accion["cuadro"], accion["inicio"], accion["fin"]), (37, 37, 53))

    def test_recuperar_cortes_de_una_pareja_anterior_sin_repetir_detectores(self):
        from luces_v2.video import Clip, mascara_cortes

        frames = np.zeros((6, 90, 160, 3), np.uint8)
        frames[3:] = 255
        esperado = [False, False, False, True, False, False]
        np.testing.assert_array_equal(mascara_cortes("demo", 6, frames), esperado)
        with patch.object(Clip, "__init__", return_value=None), patch.object(
                Clip, "frames", return_value=list(enumerate(frames))):
            np.testing.assert_array_equal(mascara_cortes("demo", 6), esperado)
            with self.assertRaises(OSError):
                mascara_cortes("demo", 7)

    def test_interpolar_y_validar_solo_con_anclas_del_mismo_tramo(self):
        import video_revision as VR
        import scouting_v2 as SV

        t = 10
        kp = np.full((t, 2, 12, 2), np.nan, np.float32)
        sc = np.zeros((t, 2, 12), np.float32)
        pres = np.zeros((t, 2), bool)
        mask = np.ones(t, bool)
        mask[7] = False
        cortes = np.zeros(t, bool)
        cortes[4] = True
        for k in (0, 2, 6, 8):
            pres[k, 0] = True
            kp[k, 0] = k
            sc[k, 0] = 1
        pres[2, 1] = True
        kp[2, 1] = 5
        sc[2, 1] = 1
        self.assertIsNone(VR.valida_inventadas(kp, sc, pres, mask, t, paso=1, cortes=cortes))
        kp, sc, origen, hueco = VR.inventa_poses(kp, sc, pres, mask, t, cortes)
        np.testing.assert_array_equal(origen[:, 0], [0, 1, 0, 2, 2, 2, 0, -1, 0, 2])
        np.testing.assert_array_equal(hueco[:, 0], [0, 1, 0, 1, 2, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(kp[:7, 0, 0, 0], [0, 1, 2, 2, 6, 6, 6])
        self.assertTrue((origen[4:, 1] == -1).all())
        self.assertTrue(np.isnan(kp[4:, 1]).all())
        self.assertFalse(SV.rellenos_sin_anclas(origen, mask, cortes).any())
        # Las campañas anteriores podían rellenar desde el otro lado del corte.
        origen[3:6, 0] = 1
        origen[4:7, 1] = 2
        fuera = SV.rellenos_sin_anclas(origen, mask, cortes)
        np.testing.assert_array_equal(np.flatnonzero(fuera[:, 0]), [3, 4, 5])
        np.testing.assert_array_equal(np.flatnonzero(fuera[:, 1]), [4, 5, 6])


class Informe(unittest.TestCase):
    def test_hueco_de_calibracion_con_dos_anclas_medidas_del_mismo_plano(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "prueba"
            d.mkdir()
            C.escribe_json(d / "estado.json", dict(clip=d.name, version=C.VERSION,
                           etapas={"pista": {"archivos": {"scout": "presente"}}}))
            origen = np.zeros((3, 2), np.int8)
            np.savez(C.archivo(d, "poses"), fps=30, mask=np.ones(3, bool),
                     B=np.zeros((3, 2, 4)), pres=np.ones((3, 2), bool), tipo=origen,
                     origen=origen, KP=np.ones((3, 2, 43, 2)), SC=np.ones((3, 2, 43)), W=640, H=480)
            np.savez(C.archivo(d, "scout"), fps=30, estado=[[0, 0], [1, 1], [0, 0]],
                     x=[[-1.1, 1.1], [-1, 1], [-.9, .9]])
            for corte in (False, True):
                np.savez(C.archivo(d, "pista_h"), H=np.tile(np.eye(3), (3, 1, 1)),
                         conf=[1., 0., 1.], min_conf=.35, apoyo_origen=origen,
                         cortes=[True, False, corte])
                clip = I.trayectoria(d, [1])
                self.assertEqual(clip["con_homografia"], 2)
                self.assertEqual(clip["pista_medida"], 2)
                self.assertEqual(clip["pista_interpolada"], int(not corte))
                self.assertEqual(clip["pista_interpolada_sin_homografia"], int(not corte))
                self.assertFalse(clip["procedencia"][1][4])
                self.assertEqual(clip["serie"][1][3:], [None, None, -1, -1] if corte else [-1, 1, 1, 1])

    def test_ultimo_gesto_requiere_controles_de_clip_y_de_evento_en_el_mismo_plano(self):
        escala = dict(publicable="True", s_utiles="2", pasa_dpies="True", pasa_transv="True",
                      pasa_fuera="True", fisica_completa="True")
        gesto = dict(lado="0", tipo="marcha", cuadro_inicio="12", cuadro_fin="18",
                     lado_valido="True", pose_fiable="True", pista_medida="True",
                     fisica_evento="True", publicable="True")
        otro = dict(gesto, tipo="alto", cuadro_inicio="22", cuadro_fin="28")
        previo = dict(gesto, lado="1", cuadro_inicio="1", cuadro_fin="8")
        serie = [gesto, dict(otro, cuadro_fin="31"), previo]
        for campo in ("publicable", "pose_fiable", "pista_medida", "fisica_evento", "lado_valido"):
            serie.append({**otro, campo: "False"})
        serie.append({k: v for k, v in otro.items() if k != "fisica_evento"})
        with patch.object(I, "leer_csv", return_value=[escala]):
            def consulta():
                return I.eventos(Path("demo"), {"eventos": {"resultado": "ok"}}, 30, [10], serie)

            filas, controles = consulta()
            self.assertEqual([f["ultimo_gesto_pies"] for f in filas], ["marcha", None])
            # Tres movimientos fiables en el clip, solo uno en el plano y antes de la luz.
            self.assertEqual(controles["eventos_publicables"], 3)
            filas, _ = I.eventos(Path("demo"), {"eventos": {"resultado": "ok"}}, None, [10], serie)
            self.assertTrue(all(f["ultimo_gesto_pies"] is None for f in filas))
            escala["pasa_transv"] = "False"
            filas, controles = consulta()
            self.assertTrue(all(f["ultimo_gesto_pies"] is None for f in filas))
            self.assertEqual(controles["eventos_publicables"], 0)

    def test_pose_para_el_visor_omite_articulaciones_debiles_y_poses_rellenadas(self):
        pose = {"W": 100, "H": 80, "KP": np.ones((3, 2, 43, 2)), "SC": np.ones((3, 2, 43))}
        observado = np.array([[True, False], [True, True], [False, True]])
        pose["SC"][0, 0, 21] = .2
        pose["KP"][2, 1, 5, 0] = np.nan
        a, b = I.pose_visor(pose, [0, 2], observado)["frames"]
        ausente = [None] * 3
        self.assertEqual(a[0][0], [1, 1, 1])
        self.assertEqual(a[0][4], ausente)
        self.assertEqual(a[1], [ausente] * 12)
        self.assertEqual(b[0], [ausente] * 12)
        self.assertEqual(b[1][0], ausente)

    def test_marcador_anterior_excluye_relevos_dobles_y_lecturas_imposibles(self):
        man = pd.DataFrame({
            "clip_id": list("abcdefgh"), "torneo": "paris", "event_type": ["team"] + ["individual"] * 7,
            "fotl_name": "A", "fotr_name": "B", "initiated": "", "strip_location": "",
            "left_score": pd.array([10, 15, 8, 5, 0, 145, None, 4], dtype="Int64"),
            "right_score": [9, 14, 7, 6, 1, 7, 2, 3],
            "touch": ["left", "left", "right", "left", "left", "left", "right", "double"],
        })
        perfiles, _ = I.perfiles(I.lados(man))
        self.assertEqual(perfiles.n_empate.tolist(), [1, 1])
        self.assertEqual(perfiles.puntos_empate.tolist(), [1, 0])
        self.assertEqual(perfiles.n_ventaja.tolist(), [1, 1])
        self.assertEqual(perfiles.puntos_ventaja.tolist(), [0, 0])
        self.assertEqual(perfiles.puntos_desventaja.tolist(), [1, 1])

    def test_lee_modelo_v1_con_tasas_y_sin_aceptados(self):
        tasas = {"n": 441, "acierto": 293 / 441, "aceptados": 108, "acierto_aceptados": 84 / 108}
        cuentas = {"n": 441, "aciertos": 293, "aceptados": 108, "aciertos_aceptados": 84}
        self.assertEqual(I.resumen_prueba(tasas), cuentas)
        self.assertEqual(I.resumen_prueba(cuentas), cuentas)
        tasas.update(aceptados=0, acierto_aceptados=None)
        self.assertEqual(I.resumen_prueba(tasas)["aciertos_aceptados"], 0)


class Revisiones(unittest.TestCase):
    def test_prioridad_explicita_independiente_del_punto(self):
        datos = {"sha256_video": "1" * 64, "torneo": "parisfoil2022"}
        e = {"lectura": "dos", "ancla": 105}
        r = {**datos, "id": "prueba", "ancla": 105, "inicio": "neither", "prioridad": "left"}
        self.assertEqual(M.etiqueta_revision(r, datos, e), ("parisfoil2022", 0, 2))
        for etiqueta in (None, "neither"):
            self.assertEqual(M.etiqueta_revision(dict(r, prioridad=etiqueta), datos, e)[1], M.SIN_ETIQUETA)
        self.assertEqual(M.etiqueta_revision(r, datos, dict(e, lectura="left"))[1], M.SIN_ETIQUETA)
        for cambio in ({"sha256_video": "0" * 64}, {"torneo": "otro"}, {"ancla": 106}):
            with self.assertRaises(ValueError):
                M.etiqueta_revision({**r, **cambio}, datos, e)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "revisiones.json"
            paquete = {"formato": "fencingly.revisiones/1", "arma": "foil", "revisiones": [r]}
            C.escribe_json(p, paquete)
            self.assertEqual(M.leer_revisiones(p), {"prueba": r})
            for error in ([r, dict(r, id="otro")], [dict(r, prioridad=True)], [dict(r, ancla=True)]):
                C.escribe_json(p, dict(paquete, revisiones=error))
                with self.assertRaises(ValueError):
                    M.leer_revisiones(p)

    def test_entrena_serie_separando_el_objetivo_y_los_torneos(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(12)
        torneos = ["anaheimfoil2019", "bonnfoil2022", "parisfoil2022"]
        x = rng.normal(size=(12, 2, E.PASOS, len(E.CANALES))).astype(np.float32)
        x[..., -2:] = 1
        filas = [M.Ejemplo(str(i), t, x[i], i % 2, i % 3) for i, t in enumerate(torneos * 4)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, "dispositivo", return_value="cpu"):
            p = Path(tmp) / "modelos" / "revision"
            p.mkdir(parents=True)
            with contextlib.redirect_stdout(io.StringIO()):
                M.ajustar(filas, "serie", p, 1, {}, objetivo="prioridad")
                info = M.ajustar(filas, "serie", p, 2, {}, objetivo="prioridad")
                with self.assertRaisesRegex(ValueError, "cambiado"):
                    M.ajustar(filas, "serie", p, 3, {})
            self.assertEqual(info["reparto"]["prueba"]["prioridades"], 4)
            predictor = M.cargar(Path(tmp), "revision")
            r = M.estimar({"lectura": "dos"}, predictor)
            self.assertEqual(r["objetivo"], "prioridad")
            self.assertEqual(r["motivo"], "validacion_insuficiente")
            self.assertIsNone(r["lado"])


class Evidencia(unittest.TestCase):
    def test_corte_en_la_ventana_previa_acota_serie_y_velocidad(self):
        total, ancla = 100, 90
        kp = np.ones((total, 2, 63, 2), np.float32)
        cajas = np.tile([[0.1, 0.2, 0.3, 0.8], [0.7, 0.2, 0.9, 0.8]], (total, 1, 1))
        # El recorte de vídeo ya arranca en el 53. Los cortes de las poses son absolutos.
        cuadros = np.arange(53, ancla + 1)
        with tempfile.TemporaryDirectory() as tmp:
            poses, luces, salida = [Path(tmp) / p for p in ("poses.npz", "luces.csv", "mov.npz")]
            luces.write_text("canal,lado,cuadro_encendido,discordante\nroja,L,90,False\n")
            for ultimo in (70, 85, 90):
                with self.subTest(corte=ultimo):
                    cortes = np.zeros(total, bool)
                    cortes[[45, 64, ultimo, 95]] = True
                    np.savez(poses, T=total, H=100, fps=25, KP=kp, SC=np.ones(kp.shape[:-1]),
                             pres=np.ones((total, 2), bool), origen=np.zeros((total, 2)),
                             mask=np.ones(total, bool), B=cajas, cortes=cortes)
                    with patch.object(E, "plano_previo", return_value=(53, cuadros)), patch(
                            "luces_v2.video.estimate_pan", return_value=np.zeros(13)) as pan:
                        E.extraer("demo", poses, luces, salida)
                    with np.load(salida) as z:
                        self.assertEqual(z["desde"], ultimo)
                        np.testing.assert_array_equal(z["serie"][:, :, -1],
                                                      np.tile(np.arange(40, 90) >= ultimo, (2, 1)))
                        self.assertEqual(bool(z["hay_velocidad"]), ultimo == 70)
                    if ultimo == 70:
                        np.testing.assert_array_equal(pan.call_args.args[0], np.arange(78, 91))
                    else:
                        pan.assert_not_called()

    def test_mano_oculta_conserva_tronco_y_pies(self):
        kp = np.ones((50, 2, 63, 2), np.float32)
        kp[:, :, E.TOBILLOS[0], 0] += 50
        sc = np.ones(kp.shape[:-1])
        sc[:, 0, E.MANOS_RAIZ[1]] = 0.1
        x = E.secuencia(kp, sc, np.zeros((50, 2)), np.ones(50, bool), np.full((50, 2), 100), 25, 50)
        np.testing.assert_array_equal(x[:, :, -1], 1)
        np.testing.assert_array_equal(x[0, :, -2], 0)
        np.testing.assert_array_equal(x[1, :, -2], 1)
        np.testing.assert_array_equal(x[0, :, 2:4], 0)
        np.testing.assert_allclose(x[0, :, 5], 0.5)

    def test_luces_inconsistentes_no_deciden(self):
        izq = dict(canal="roja", lado="L", cuadro_encendido=45, discordante=False)
        der = dict(canal="verde", lado="R", cuadro_encendido=48, discordante=False)
        self.assertEqual(E.luces([izq, der], 30, 80), ("dos", 45, 0.1))
        self.assertEqual(E.luces([izq], 30, 80), ("left", 45, None))
        for otra in (izq, dict(der, canal="blanca"), dict(der, discordante=True),
                     dict(der, cuadro_encendido=60), dict(der, cuadro_encendido=45.5),
                     dict(der, t_encendido_s=0.5)):
            self.assertIsNone(E.luces([izq, otra], 30, 80)[1])

    def test_sin_datos_posteriores_ni_interpolacion(self):
        kp = np.random.default_rng(0).normal(50, 10, (80, 2, 63, 2)).astype("f")
        sc = np.ones(kp.shape[:-1])
        origen = np.zeros((80, 2))
        origen[26, 1] = 1
        args = (kp, sc, origen, np.ones(80, bool), np.full((80, 2), 100), 25, 50)
        x = E.secuencia(*args)
        self.assertFalse(x[1, 26].any())
        self.assertTrue(x[0, 26, -1])
        kp[50:] = np.nan
        kp[26, 1] = 1e6
        np.testing.assert_array_equal(E.secuencia(*args), x)

    def test_espejo_y_reanudacion_exacta(self):
        torch.set_num_threads(1)
        for tipo, dims in [("ventana", (2, 2)), ("serie", (2, E.PASOS, len(E.CANALES)))]:
            modelo = M.Modelo(tipo)
            x = torch.randn((6, *dims))
            a, b = modelo(x)
            c, d = modelo(x.flip(1))
            torch.testing.assert_close(a.flip(1), c)
            if tipo == "serie":
                torch.testing.assert_close(b[:, [1, 0, 2]], d)
        rng = np.random.default_rng(34)
        filas = [M.Ejemplo(str(i), torneo, rng.random((2, 2), dtype=np.float32), i % 2, -100)
                 for i, torneo in enumerate(["anaheimfoil2019", "bonnfoil2022", "parisfoil2022"] * 6)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, "dispositivo", return_value="cpu"):
            a = Path(tmp) / "a"
            b = Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                M.ajustar(filas, "ventana", a, 1, {})
                r1 = M.ajustar(filas, "ventana", a, 3, {})
                r2 = M.ajustar(filas, "ventana", b, 3, {})
                self.assertEqual(r1, r2)
                self.assertFalse(r1["habilitado"])
                filas[0].x[0, 1] += 1
                with self.assertRaisesRegex(ValueError, "ha cambiado"):
                    M.ajustar(filas, "ventana", a, 4, {})


if __name__ == "__main__":
    unittest.main()
