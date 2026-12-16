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

    def test_sin_interpolar_a_traves_de_un_corte(self):
        xy = np.zeros((5, 2, 2))
        xy[1::2] = np.nan
        _, estado = SV._rellena(xy, np.ones(5, bool), 30., np.arange(5) == 2)
        self.assertEqual(estado[:, 0].tolist(), [0, -1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
