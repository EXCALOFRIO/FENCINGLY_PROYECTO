"""Regresiones pequeñas, sin red ni pesos externos. Ejecutar con unittest discover -s tests."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import fencingly  # añade los módulos del proyecto hasta en el lanzador de unittest
import campana as C
import evidencia_florete as E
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
        self.args = SimpleNamespace(hasta="eventos", trabajo=self.raiz, descargar=False)
        for mock in (
            patch.multiple(R, TRABAJO=self.raiz, PISTA=self.raiz, DESCARGAS=self.raiz / "videos"),
            patch.object(R, "dispositivo", return_value="cpu"),
            patch.object(R, "video", return_value=str(self.video)),
            patch.object(C, "preparar_video", return_value=self.video),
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


class Evidencia(unittest.TestCase):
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
