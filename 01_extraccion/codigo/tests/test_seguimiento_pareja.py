"""Pruebas de CPU con cajas normalizadas, sin vídeo ni detectores."""
import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

CODIGO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODIGO))
import extrae_pareja as EP


def pareja(n=30):
    cajas = np.tile([[0.07, 0.45, 0.43, 0.75], [0.61, 0.45, 0.85, 0.75]], (n, 1, 1))
    return cajas, np.ones((n, 2), bool), np.ones(n, bool)


class ReferenciaRival(unittest.TestCase):
    def test_activacion_y_recorte_desde_procesa(self):
        cajas, _, _ = pareja()
        cajas[8:, 0, [1, 3]] = [0.32, 0.48]
        args = (cajas.reshape(-1, 4) * 1000, np.repeat(np.arange(30), 2), 1000, 1000, 30)
        for opcion, recorte in ((None, 0), ("0", 0), ("1", 8), ("rival", 22)):
            with self.subTest(opcion=opcion), patch.dict(os.environ):
                if opcion is None:
                    os.environ.pop("FENCINGLY_SALTO_PIE", None)
                else:
                    os.environ["FENCINGLY_SALTO_PIE"] = opcion
                modulo = runpy.run_path(str(CODIGO / "extrae_pareja.py"))
                r = modulo["procesa"](*args)
                self.assertEqual(r["saltos_pie"], recorte)
                self.assertEqual(r["recortados"], recorte)
                self.assertEqual(r["faltan"], 0)
                self.assertEqual(r["mask"].sum(), 30 - recorte)
                self.assertEqual(r["ini"], 8 if opcion == "1" else 0)
                self.assertEqual("SALTO_PIE=rival" in r["motivo"], opcion == "rival")
                if opcion == "rival":
                    np.testing.assert_array_equal(r["tipo"][8:, 0], 2)
                    np.testing.assert_allclose(r["Be"][:, 0], np.tile(cajas[7, 0], (30, 1)))

    def test_el_deportista_puede_ser_el_tramo_corto(self):
        # Reproduce el defecto de SALTOS §5. La regla archivada conserva al intruso.
        archivo = CODIGO.parents[1] / "02_validacion/auditoria/saltos_2026-10-09/regla.py"
        regla_antigua = runpy.run_path(str(archivo))["saltos_pie"]
        for lado in (0, 1):
            cajas, pres, mask = pareja()
            cajas[8:, lado, [1, 3]] = [0.32, 0.48]
            antes = cajas.copy()
            _, malos = regla_antigua(cajas.copy(), pres.copy(), mask)
            self.assertEqual(malos, [(lado, i) for i in range(8)])
            for paso in (1, -1):
                descartes = EP.descartes_por_rival(cajas[::paso], pres[::paso], mask[::paso])
                esperado = np.zeros_like(pres)
                esperado[8:, lado] = True
                np.testing.assert_array_equal(descartes[::paso], esperado)
            np.testing.assert_array_equal(cajas, antes)
            self.assertTrue(pres.all() and mask.all())

    def test_caja_suelta_exige_confirmacion_a_ambos_lados(self):
        cajas, pres, mask = pareja()
        cajas[[0, 12, -1], 0, 1:4:2] = [0.32, 0.48]
        self.assertEqual(np.argwhere(EP.descartes_por_rival(cajas, pres, mask)).tolist(), [[12, 0]])

    def test_se_abstiene_si_cambian_los_dos_o_los_extremos_discrepan(self):
        cajas, pres, mask = pareja()
        cajas[10:, 0, [1, 3]] = [0.32, 0.48]
        cajas[20:, 1, [1, 3]] = [0.32, 0.48]
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())
        cajas[10:, 1, [1, 3]] = [0.06, 0.23]
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())

    def test_sin_referencia_contigua_no_quita(self):
        cajas, pres, mask = pareja()
        cajas[12:, 0, [1, 3]] = [0.32, 0.48]
        mask[11] = False
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())
        mask[:] = True
        pres[4:12, 1] = False
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())
        pres[4:12, 1] = True
        cajas[12:, 1] = np.nan
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())
        cajas[12:, 1] = np.inf
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())

    def test_no_descarta_por_perspectiva_ni_por_movimiento_comun(self):
        cajas, pres, mask = pareja()
        cajas[10:, :, 1:4:2] -= 0.29
        cajas[15:, 1, 1:4:2] += 0.13
        self.assertFalse(EP.descartes_por_rival(cajas, pres, mask).any())

    @patch.object(EP, "SALTO_PIE", False)
    def test_procesa_conserva_contrato_y_redetecciones_al_reestimar(self):
        cajas, pres, _ = pareja()
        cajas[10:16, 0, [1, 3]] = [0.32, 0.48]
        pres[5:7, 1] = pres[12, 0] = pres[22, 0] = False
        # En el otro lado queda un hueco junto a una redetección válida desplazada.
        # Reestimar ese lado cambiaría Be sin que hubiera descartes allí.
        cajas[5, 1, ::2] += 0.03
        cajas[6, 1] = np.nan
        detecciones = cajas[pres] * 1000
        cuadros = np.nonzero(pres)[0]
        redet = [(cajas[5, 1] * 1000, None, 1.0), None,
                 (cajas[12, 0] * 1000, None, 1.0), (cajas[22, 0] * 1000, None, 1.0)]
        with patch.object(EP.RD, "redetecta_cuadro", side_effect=redet * 2):
            args = detecciones, cuadros, 1000, 1000, len(cajas)
            with patch.object(EP, "SALTO_PIE_RIVAL", False):
                base = EP.procesa(*args, yolo=object(), frames=[None] * len(cajas))
            with patch.object(EP, "SALTO_PIE_RIVAL", True):
                nuevo = EP.procesa(*args, yolo=object(), frames=[None] * len(cajas))
        self.assertEqual(base.keys(), nuevo.keys())
        self.assertEqual(base["saltos_pie"], 0)
        self.assertEqual(base["tipo"][12, 0], 3)
        np.testing.assert_allclose(base["B"], cajas)
        self.assertEqual(nuevo["saltos_pie"], 6)
        self.assertEqual(nuevo["faltan"], 7)
        self.assertEqual(nuevo["tipo"][5, 1], 3)
        self.assertEqual(nuevo["tipo"][22, 0], 3)
        for k in ("B", "Be", "pres", "tipo"):
            np.testing.assert_array_equal(nuevo[k][:, 1], base[k][:, 1])
        self.assertTrue(nuevo["mask"].all())
        self.assertTrue(np.isnan(nuevo["B"][10:16, 0]).all())
        np.testing.assert_array_equal(nuevo["tipo"][10:16, 0], 1)
        np.testing.assert_allclose(nuevo["Be"][10:16, 0], cajas[:6, 0])
        self.assertIn("SALTO_PIE=rival", nuevo["motivo"])


if __name__ == "__main__":
    unittest.main()
