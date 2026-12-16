"""Geometría sintética sin vídeos ni modelos."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pista_lineas as PL
import scouting_v2 as SV
import zona_tocado as Z


class Marcas(unittest.TestCase):
    def setUp(self):
        self.marcas = [np.float32([[x, 300], [x, 380]]) for x in (120, 320, 520)]
        self.obs = PL.FrameObs(trans=self.marcas, polarity=[1, 1, 1])
        self.pies = np.float32([[220, 340], [420, 340]])
        self.altura = np.full(2, 165.)

    def test_escala_signo_y_centro(self):
        hip, = PL.hipotesis_central(self.obs, self.pies, self.altura, Z.CFG_PISTA)
        np.testing.assert_allclose(PL.to_m(hip[1], self.pies), [[-1, 0], [1, 0]], atol=1e-5)

    def test_paneo_uniforme_no_acumula_perspectiva_y_conserva_zoom(self):
        puntos = np.float32([(x, y) for x in range(40, 640, 80) for y in range(50, 350, 80)])
        movidos = puntos + np.float32([5, -2])
        movidos[::6] += 20
        G, n = PL.movimiento_camara(puntos, movidos, paneo=True)
        np.testing.assert_array_equal(G, [[1, 0, 5], [0, 1, -2], [0, 0, 1]])
        self.assertEqual(n, 26)
        G, _ = PL.movimiento_camara(puntos, puntos * 1.08, paneo=True)
        np.testing.assert_allclose(G, np.diag([1.08, 1.08, 1]), atol=1e-4)

    def test_pies_independientes_sin_duplicar_un_apoyo_ausente(self):
        k = np.zeros((26, 3), np.float32)
        k[20], k[24] = [10, 30, 1], [20, 40, 1]
        k[15] = [3, 55, 1]
        np.testing.assert_array_equal(Z.apoyo(k), [15, 35])
        self.assertTrue(np.isnan(Z.apoyos_pies(k)[1]).all())
        k[16] = [45, 37, .9]
        np.testing.assert_array_equal(Z.apoyos_pies(k), [[15, 35], [45, 37]])
        np.testing.assert_array_equal(Z.apoyo(k), [30, 36])

    def test_rechaza_escala_color_y_centro_incompatibles(self):
        self.assertFalse(PL.hipotesis_central(self.obs, self.pies, self.altura / 2, Z.CFG_PISTA))
        self.obs.polarity[1] = -1
        self.assertFalse(PL.hipotesis_central(self.obs, self.pies, self.altura, Z.CFG_PISTA))
        self.obs.polarity[1] = 1
        self.marcas[1][:, 0] += 65
        self.assertFalse(PL.hipotesis_central(self.obs, self.pies, self.altura, Z.CFG_PISTA))

    def test_necesita_consenso_dentro_del_mismo_plano(self):
        cfg = {**Z.CFG_PISTA, "marcas_centrales": True}
        feats = [PL.FrameFeat(np.empty((0, 4)), np.eye(3), False, 20) for _ in range(6)]
        feats[2].G = None
        with patch.object(PL, "observe", return_value=self.obs):
            cal = PL.calibrate(feats, [self.pies] * 6, [self.altura] * 6, cfg, (640, 480))
        self.assertEqual(cal["cortes"].tolist(), [True, False, True, False, False, False])
        self.assertTrue(np.isnan(cal["H"][:2]).all())
        self.assertTrue(np.isfinite(cal["H"][2:]).all())

    def test_asocia_por_el_peor_extremo_y_rechaza_polaridades_ambiguas(self):
        H, _ = PL.ajusta_centrales(self.marcas, 1.5)
        falsa = self.marcas[1] + [[-32, 0], [32, 0]]
        obs = PL.FrameObs(trans=[falsa, *self.marcas], polarity=[1, 1, 1, 1])
        elegidas, xs = PL.identifica_centrales(H, obs, Z.CFG_PISTA)
        np.testing.assert_array_equal(elegidas, self.marcas)
        self.assertEqual(xs, [-2, 0, 2])
        obs.polarity = [-1, -1, 1, 1]
        self.assertEqual(PL.identifica_centrales(H, obs, Z.CFG_PISTA), ([], []))

    def test_ajuste_con_seis_extremos_controlados(self):
        self.marcas[1][:, 0] += 4
        H, _ = PL.ajusta_centrales(self.marcas, 1.5)
        # La recta central contribuye al ajuste después del contraste independiente.
        self.assertLess(abs(PL.to_m(H, self.marcas[1])[0, 0]), .04)
        self.marcas[1][0, 0] += 24
        self.assertIsNone(PL.ajusta_centrales(self.marcas, 1.5)[0])
        self.marcas[1] = self.marcas[1][::-1]
        self.assertIsNone(PL.ajusta_centrales(self.marcas, 1.5)[0])

    def test_sin_interpolar_a_traves_de_un_corte(self):
        xy = np.zeros((5, 2, 2))
        xy[1::2] = np.nan
        _, estado = SV._rellena(xy, np.ones(5, bool), 30., np.arange(5) == 2)
        self.assertEqual(estado[:, 0].tolist(), [0, -1, 0, 1, 0])

    def test_dos_marcas_no_cambian_la_escala_central(self):
        cfg = {**Z.CFG_PISTA, "marcas_centrales": True}
        feats = [PL.FrameFeat(np.empty((0, 4)), np.eye(3), False, 20) for _ in range(4)]
        parcial = PL.FrameObs(trans=[self.marcas[0], self.marcas[1] + [20, 0]], polarity=[1, 1])
        with patch.object(PL, "observe", side_effect=[self.obs] * 3 + [parcial]):
            cal = PL.calibrate(feats, [self.pies] * 4, [self.altura] * 4, cfg, (640, 480))
        self.assertEqual(cal["method"][3], "propagated")
        self.assertLess(cal["conf"][3], cal["conf"][2])
        np.testing.assert_allclose(cal["H"][3], cal["H"][2], atol=1e-6)

    def test_dos_marcas_confirman_solo_un_paneo_pequeno_y_uniforme(self):
        H = PL.hipotesis_central(self.obs, self.pies, self.altura, Z.CFG_PISTA)[0][1]
        lineas = np.array(self.marcas[:2]) + [10, 0]
        ajustada = PL.confirma_desplazamiento(H, lineas, [-2, 0])
        np.testing.assert_allclose(PL.to_m(ajustada, self.pies + [10, 0]),
                                   PL.to_m(H, self.pies), atol=1e-6)
        np.testing.assert_array_equal(ajustada[1:], H[1:])
        self.assertIsNone(PL.confirma_desplazamiento(H, lineas + [8, 0], [-2, 0]))
        self.assertIsNone(PL.confirma_desplazamiento(H, lineas, [-5, -2]))
        lineas[1, 1, 0] -= 15
        self.assertIsNone(PL.confirma_desplazamiento(H, lineas, [-2, 0]))

    def test_sin_contaminar_ventana_o_velocidad_al_cambiar_de_plano(self):
        cortes = np.arange(12) == 6
        util = np.ones(12, bool)
        cal = {"cortes": cortes, "H": np.tile(np.eye(3), (12, 1, 1)), "conf": np.ones(12)}
        self.assertEqual(Z._ventana(cal, 6, 30), [6, 7])
        self.assertNotIn(6, Z._ventana(cal, 5, 30))
        pies = np.tile([[-1., 0.], [1., 0.]], (12, 1, 1))
        pies[6:, :, 0] += 4
        xy, _ = SV.mediciones(cal["H"], cal["conf"], pies, 0.35, 30, util, cortes)
        np.testing.assert_array_equal(xy, pies)
        util[7] = False
        self.assertEqual(list(SV.tramos(util, cortes)), [slice(0, 6), slice(6, 7), slice(8, 12)])

    def test_estabiliza_cada_plano_en_su_primer_cuadro(self):
        paneo = np.array([[1., 0., 7.], [0., 1., -2.], [0., 0., 1.]])
        feats = [PL.FrameFeat(np.empty((0, 4)), paneo, False, 25) for _ in range(4)]
        m = PL.estabilizacion(feats, [True, False, False, True])
        np.testing.assert_allclose(m[2] @ paneo @ paneo, np.eye(3))
        np.testing.assert_allclose(m[3], np.eye(3))


if __name__ == "__main__":
    unittest.main()
