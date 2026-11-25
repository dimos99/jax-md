"""sd_with_shear under an oscillatory shear protocol.

gamma_xy(t) = 0.7 sin(w t) through flips +1, 0, -1, 0: the stored flip count
and tilt follow gamma(t), nothing jumps, no step fails, and the imposed
ambient spin is -gdot(t)/2 with gdot the exact derivative of the protocol
(not a difference of float strains).
"""

from absl.testing import absltest

import jax

from jax_md import test_util

import shear_protocol_utils

jax.config.parse_flags_with_absl()


class SDShearProtocolTest(test_util.JAXMDTestCase):

  def test_oscillatory_protocol_through_flips(self):
    out = shear_protocol_utils.run_oscillatory('sd')
    self.assertEqual(out['flips'], shear_protocol_utils.EXPECTED_FLIPS)
    self.assertEqual(out['errors'], 0)
    self.assertLess(out['max_tilt_error'], 2e-5)
    self.assertLess(out['max_nonaffine'], 0.3)
    self.assertLess(out['max_omega_rel_error'], 1e-5)


if __name__ == '__main__':
  absltest.main()
