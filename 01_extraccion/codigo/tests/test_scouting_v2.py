"""Contratos y geometría de scouting v2 con dos trayectorias de posición conocida."""
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pista_lineas as PL
import scouting_v2 as SV


class Proyeccion(unittest.TestCase):
    def test_centro_real_horizonte_y_matrices_singulares(self):
        H = np.tile(np.eye(3), (8, 1, 1))
        H[1] = 0
        H[2, 1] = H[2, 0]
        H[3, 2] = [1, 0, -1]
        H[4, 2] = [1, 0, -1 + np.finfo(np.float32).eps / 2]
        H[5, 1, 2] = np.nan
        pies = np.tile([[1., 0.], [2., 0.]], (8, 1, 1))
        pies[0] = [[0, 0], [np.inf, 0]]
        conf = np.array([0.35, 1, 1, 1, 1, 1, np.inf, 0.349])
        xy, mot = SV._proyecta(H, conf, pies, 0.35)
        esperado = np.full((8, 2), SV.MOTIVOS.index("sin_h"), np.int8)
        esperado[0] = [-1, SV.MOTIVOS.index("sin_pies")]
        esperado[3:5, 1] = -1
        np.testing.assert_array_equal(mot, esperado)
        self.assertTrue(np.isnan(xy[mot >= 0]).all())
        np.testing.assert_allclose(xy[mot < 0], [[0, 0], [2, 0], [2, 0]], atol=1e-6)

    def test_equivalencia_con_to_m_por_punto(self):
        rng = np.random.default_rng(194)
        H = np.tile(np.array([[0.013, 0., -6.4], [0., 0.01, -3.6], [0., 0., 1.]]), (200, 1, 1))
        H[:, 2, :2] = rng.uniform(-1e-4, 1e-4, (len(H), 2))
        pies = rng.uniform([0, 100], [1280, 720], (len(H), 2, 2))
        xy, mot = SV._proyecta(H, np.ones(len(H)), pies, 0.35)
        ref = [[PL.to_m(h, pie[None])[0] for pie in par] for h, par in zip(H, pies)]
        np.testing.assert_array_equal(xy, ref)
        np.testing.assert_array_equal(mot, -1)

    def test_mediana_equivalente_en_bordes_y_huecos(self):
        rng = np.random.default_rng(51)
        for largo in (0, 1, 2, 3, 9, 73):
            for dtype in (np.float32, np.float64):
                x = rng.normal(size=largo).astype(dtype)
                x[::4], x[1::11], x[5::17] = np.nan, np.inf, -np.inf
                for w in (1, 3, 6, 9, 15, 101):
                    esperado = np.full(largo, np.nan)
                    for k in range(largo):
                        v = x[max(0, k - w // 2):k + w // 2 + 1]
                        v = v[np.isfinite(v)]
                        if len(v) >= 3:
                            esperado[k] = np.median(v)
                    np.testing.assert_array_equal(SV._mediana_movil(x, w), esperado)


class Posiciones(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name)

    def guarda(self, H, pies, conf, mask, fps):
        np.savez(self.raiz / "pista_h_a.npz", H=H, pies=pies, conf=conf, fps=fps,
                 cuadro_tocado=len(H) // 2, min_conf=0.35)
        np.savez(self.raiz / "poses_a.npz", mask=mask)

    def test_un_salto_compartido_por_dos_velocidades_conserva_el_vecino(self):
        n = 21
        H = np.tile(np.eye(3), (n, 1, 1))
        for opcion in (None, "simultanea"):
            with patch.dict(os.environ):
                if opcion is None:
                    os.environ.pop("FENCINGLY_SCOUT_VELOCIDAD", None)
                else:
                    os.environ["FENCINGLY_SCOUT_VELOCIDAD"] = opcion
                posiciones = runpy.run_path(SV.__file__)["posiciones"]
            for lado in (0, 1):
                for paso in (1, -1):
                    pies = np.tile([[-1., 0.], [1., 0.]], (n, 1, 1))
                    pies[10, lado, 0] += 0.4
                    self.guarda(H, pies[::paso], np.ones(n), np.ones(n, bool), 30.)
                    d = posiciones("a", self.raiz)
                    estado = d["estado"][::paso]
                    esperado = np.full((n, 2), SV.ESTADO_MEDIDO)
                    esperado[10, lado] = SV.ESTADO_INTERP
                    if opcion is None:
                        esperado[10 + paso, lado] = SV.ESTADO_INTERP
                    np.testing.assert_array_equal(estado, esperado)
                    np.testing.assert_array_equal(d["x"], np.tile([-1., 1.], (n, 1)))

    def test_paneo_recupera_metros_y_solo_rellena_huecos_cortos_utiles(self):
        t = np.arange(90)
        x = np.stack([-2 + t / 32, 1.5 + t / 64], axis=1)
        y = np.tile([0.25, -0.25], (len(t), 1))
        # Cámara con paneo de 2 píxeles por cuadro, 64 píxeles por metro.
        H = np.tile(np.diag([1 / 64, 1 / 64, 1.]), (len(t), 1, 1))
        H[:, 0, 2] = -5 - t / 32
        H[:, 1, 2] = -3
        pies = np.stack([64 * (x + 5) + 2 * t[:, None], 64 * (y + 3)], axis=2)
        conf = np.ones(len(t))
        mask = np.ones(len(t), bool)
        H[0] = 0
        pies[6, 0] = np.nan
        conf[15:25] = 0  # 0,5 s exactos
        conf[34:45] = 0  # un cuadro de más
        mask[51:54] = False
        pies[-1, 1] = np.nan
        self.guarda(H, pies, conf, mask, 20.)
        d = SV.posiciones("a", self.raiz)

        estado = np.full((len(t), 2), SV.ESTADO_MEDIDO, np.int8)
        estado[6, 0] = estado[15:25] = SV.ESTADO_INTERP
        estado[0] = estado[34:45] = estado[51:54] = estado[-1, 1] = SV.ESTADO_NADA
        np.testing.assert_array_equal(d["estado"], estado)
        np.testing.assert_array_equal(d["util"], mask)
        np.testing.assert_array_equal(d["motivo"][0], SV.MOTIVOS.index("sin_h"))
        self.assertEqual(d["motivo"][-1, 1], SV.MOTIVOS.index("sin_pies"))
        np.testing.assert_array_equal(d["motivo"][estado >= 0], -1)
        x[estado < 0] = y[estado < 0] = np.nan
        np.testing.assert_array_equal(d["x"], x)
        np.testing.assert_array_equal(d["y"], y)
        np.testing.assert_array_equal(d["sep"], x[:, 1] - x[:, 0])
        np.testing.assert_allclose(d["vel"][61], [20 / 32, 20 / 64])
        self.assertTrue(np.isnan(d["vel"][~mask]).all())
        self.assertIsNone(SV.x_en(d, 40))
        self.assertEqual(SV.x_en(d, 45), x[45].mean())
        resumen = SV.resumen(d)
        self.assertEqual(resumen["frac_ambos"], round(74 / 87, 4))
        for k in ("frac_x_en_pista", "frac_sep_ok", "frac_vel_ok"):
            self.assertEqual(resumen[k], 1.)

        salida = SV.escribe(d, self.raiz)
        self.assertFalse(salida.with_name(salida.name + ".part").exists())
        with np.load(salida, allow_pickle=False) as archivo:
            self.assertEqual(set(archivo.files), set(d) | {"motivos"})
            np.testing.assert_array_equal(archivo["motivos"], SV.MOTIVOS)
            for clave, valor in d.items():
                np.testing.assert_array_equal(archivo[clave], valor)
            for clave in ("x", "y", "x_suave", "vel", "sep", "conf_h"):
                self.assertEqual(archivo[clave].dtype, np.float32)
            for clave in ("estado", "motivo"):
                self.assertEqual(archivo[clave].dtype, np.int8)

    def test_serie_vacia_mascara_corta_y_fps_invalido(self):
        self.assertIsNone(SV.posiciones("a", self.raiz))
        for n, fps in ((0, 0.), (4, -1.), (4, np.nan), (4, np.inf)):
            with self.subTest(n=n, fps=fps):
                self.guarda(np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 2, 2)),
                            np.ones(n), np.ones(n // 2, bool), fps)
                d = SV.posiciones("a", self.raiz)
                self.assertEqual(d["fps"], 30.)
                self.assertEqual(d["x"].shape, (n, 2))
                self.assertEqual(SV.resumen(d)["n_utiles"], n // 2)
                self.assertTrue(np.isnan(d["x"][n // 2:]).all())

    def test_medicion_por_clip_sin_reescribir_datos(self):
        n = 21
        mask = np.ones(n, bool)
        cajas = np.tile([[0.07, 0.45, 0.43, 0.75], [0.61, 0.45, 0.85, 0.75]], (n, 1, 1))
        cajas[:6, 0, [1, 3]] = [0.32, 0.48]
        np.savez(self.raiz / "revision_a.npz", B=cajas, pres=np.ones((n, 2), bool), mask=mask)
        self.guarda(np.tile(np.eye(3), (n, 1, 1)), np.tile([[-1., 0.], [1., 0.]], (n, 1, 1)),
                    np.ones(n), mask, 30.)
        antes = {p: p.stat().st_mtime_ns for p in self.raiz.iterdir()}
        programa = Path(__file__).with_name("medir_seguimiento.py")
        salida = subprocess.check_output([sys.executable, str(programa), "--trabajo", str(self.raiz), "a"])
        medidas = json.loads(salida)
        self.assertEqual(medidas["simulacion_rival"]["izquierda"], [[0, 5]])
        self.assertEqual(medidas["simulacion_rival"]["recorte"], [[0, 5]])
        self.assertEqual(medidas["simulacion_rival"]["ambos_despues"], 15)
        self.assertEqual(medidas["scout_actual"]["n_medidos"], 42)
        self.assertEqual(medidas["scout_actual"]["frac_dx_ok"], 1.)
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.raiz.iterdir()}, antes)


if __name__ == "__main__":
    unittest.main()
