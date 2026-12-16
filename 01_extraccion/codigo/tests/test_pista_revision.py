"""Etapa 7 con detecciones y una revisión de etapa 1 generadas en memoria."""
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pista as PI
import posicion as PO


class ParejaGuardada(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name)
        parche = patch.object(PI, "SCRATCH_VIEJO", self.raiz)
        parche.start()
        self.addCleanup(parche.stop)
        W, H, T = 160, 90, 18
        B = np.tile([[0.07, 0.45, 0.43, 0.75], [0.61, 0.45, 0.85, 0.75]], (T, 1, 1))
        pres = np.ones((T, 2), bool)
        pres[7, 0] = False
        cajas = B[pres] * [W, H, W, H]
        cuadros = np.nonzero(pres)[0]
        with (self.raiz / "det_a.pkl").open("wb") as fh:
            pickle.dump((cajas, cuadros, W, H, T), fh)
        tipo = np.where(pres, 0, 3).astype(np.int8)
        pres[7, 0] = True
        mask = np.ones(T, bool)
        mask[10:12] = False
        self.revision = dict(B=B, Be=B, pres=pres, mask=mask, tipo=tipo, W=W, H=H, T=T,
                             tramos=np.array([[10, 11]]), motivo="prueba", ambos=1.)
        self.ruta = self.raiz / "revision_a.npz"
        np.savez(self.ruta, **self.revision)
        self.frames = [np.zeros((H, W, 3), np.uint8)] * T

    def test_analiza_recupera_apoyo_y_excluye_redeteccion_del_suelo(self):
        # En poses se puede haber perdido una pose, sin perder la caja de referencia.
        poses = self.revision["pres"].copy()
        poses[7, 0] = False
        np.savez(self.raiz / "poses_a.npz", B=self.revision["B"], pres=poses)
        with patch.object(PI, "PISTA_REVISION", False):
            base = PI.analiza("a", frames=self.frames)
        with patch.object(PI, "PISTA_REVISION", True), patch.object(PI, "pareja") as elige:
            nuevo = PI.analiza("a", frames=self.frames)
            elige.assert_not_called()
        # El fondo uniforme permite comprobar placa y corredor hasta el rechazo de los bordes.
        self.assertFalse(base["_r"]["pres"][7, 0])
        self.assertEqual(base["_cob"][50, 48], 1)
        self.assertEqual(nuevo["_cob"][50, 48], 0)
        self.assertEqual(nuevo["_r"]["via_pareja"], "revision")
        self.assertEqual(nuevo["_r"]["tramos"], [(10, 11)])
        self.assertIsInstance(nuevo["_r"]["motivo"], str)
        self.assertIsInstance(nuevo["_r"]["ambos"], float)
        np.testing.assert_array_equal(nuevo["_r"]["cajas"], base["_r"]["cajas"])
        np.testing.assert_array_equal(nuevo["_r"]["cuadros"], base["_r"]["cuadros"])
        for clave in ("B", "Be", "pres", "tipo", "mask"):
            np.testing.assert_array_equal(nuevo["_r"][clave], self.revision[clave])
        np.testing.assert_allclose(PI._pies_caja(nuevo["_r"])[7, 0], [40, 67.5])
        self.assertEqual(nuevo["utiles"], 16)
        self.assertEqual(len(nuevo["_co"]["q"]), 32)

        # Aislar el apoyo de la detección de bordes con un plano conocido de 16 px/m.
        H = np.array([[16., 0., 80.], [0., 16., 67.5], [0., 0., 1.]])
        hg = {"H": H, "Hi": np.linalg.inv(H)}
        ap = PO.apoyos({**nuevo, "_hg": hg}, None)
        np.testing.assert_allclose(ap["C"][7], [[-2.5, 0.], [2.3, 0.]])
        self.assertTrue(np.isnan(ap["C"][10:12]).all())
        self.assertEqual(ap["n_con_los_dos"], 16)
        np.testing.assert_allclose(PI.a_imagen(hg, ap["C"][7]), PI._pies_caja(nuevo["_r"])[7])

    def test_horizonte_no_produce_coordenadas_infinitas(self):
        H = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., -1.]])
        hg = {"H": H, "Hi": np.linalg.inv(H)}
        for proyecta in (PI.a_metros, PI.a_imagen):
            datos = np.array([[[1., 2.], [2., 1.]], [[np.inf, 0.], [0., 0.]]])
            esperado = np.array([[[np.nan, np.nan], [2., 1.]], [[np.nan, np.nan], [0., 0.]]])
            np.testing.assert_array_equal(proyecta(hg, datos), esperado)
            self.assertEqual(proyecta(hg, datos[:0]).shape, (0, 2, 2))

    @patch.object(PI, "PISTA_REVISION", True)
    def test_recalcula_si_falta_revision_o_no_coincide_con_poses(self):
        np.savez(self.raiz / "poses_a.npz", B=self.revision["B"][:, ::-1])
        with self.assertWarnsRegex(UserWarning, "otra revision"):
            r = PI.analiza("a", frames=self.frames)
        self.ruta.unlink()
        sin_revision = PI.analiza("a", frames=self.frames)
        self.assertEqual(r["utiles"], 18)
        self.assertNotIn("via_pareja", r["_r"])
        np.testing.assert_array_equal(r["_r"]["B"], sin_revision["_r"]["B"])
        self.assertIn("elegidas", PI.pareja("a"))

    def test_revision_incompatible_no_contamina_las_detecciones(self):
        for cambio in (dict(T=20), dict(pres=np.ones((18, 1))), dict(mask=np.full(18, np.nan)),
                       dict(B=self.revision["B"] * 100), dict(B=np.zeros((18, 2, 4)))):
            with self.subTest(campo=list(cambio)), self.assertWarnsRegex(UserWarning, "incompatible"):
                np.savez(self.ruta, **{**self.revision, **cambio})
                self.assertIsNone(PI._pareja_guardada("a"))
        self.ruta.write_bytes(b"PK\x03\x04")
        with self.assertWarnsRegex(UserWarning, "incompatible"):
            self.assertIsNone(PI._pareja_guardada("a"))

    def test_poses_de_otra_resolucion_y_revision_antigua(self):
        np.savez(self.ruta, **{k: self.revision[k] for k in ("B", "pres", "mask", "W", "H", "T")})
        self.assertEqual(PI._pareja_guardada("a")["via_pareja"], "revision")
        np.savez(self.raiz / "poses_a.npz", W=320, H=180, T=18, B=self.revision["B"])
        with self.assertWarnsRegex(UserWarning, "dimensiones distintas de poses_"):
            self.assertIsNone(PI._pareja_guardada("a"))


if __name__ == "__main__":
    unittest.main()
