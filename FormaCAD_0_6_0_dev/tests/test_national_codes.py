"""National member checks against published examples and formulas recomputed by hand here."""

import math, unittest
from unittest.mock import patch
from workbench.core import InputError
from workbench.compliance import COUNTRIES
from workbench.national_codes import BASIS, steel_member, concrete_beam, country_table, basis
from kernels.structures.pro_codes_world import steel_capacity, russian_phi, effective_area
from kernels.structures.pro_sections import section

S = section("HEB240")
A = S["A"]
RZ = math.sqrt(S["Iz"] / A)


def cap(c, fy, L=4000, **k):
    return steel_member("HEB240", c, fy, L, -1.0, **k)["capacity_N_Nm"]


def _direct(route, params):
    """Same functions as the solver process, called here without starting a process for each check."""
    from kernels.structures import pro_codes, registration_32 as release32

    k = route.rsplit(".", 1)[1]
    f = {
        "international_steel_check": pro_codes.international_steel,
        "international_beam_design": pro_codes.international_beam,
        "steel_member_check": release32.steel_member_check,
        "rc_beam_design": release32.beam_section,
    }[k]
    return {"result": f(**params)}


class National(unittest.TestCase):
    def setUp(self):
        if self._testMethodName != "test_solver_process":
            p = patch("workbench.national_codes.invoke", _direct)
            p.start()
            self.addCleanup(p.stop)

    def test_solver_process(self):
        for c in ("US", "RU"):
            self.assertTrue(steel_member("HEB240", c, 275, 4000, -3e5)["passes"])
            self.assertTrue(concrete_beam(c, 300, 600, 30, 1e8, 8e4, 30, 420)["passes"])

    def test_every_country_runs(self):
        self.assertEqual(set(BASIS), set(COUNTRIES))
        for c in BASIS:
            with self.subTest(c):
                a = steel_member("HEB240", c, 275, 4000, -3e5, (0, 4e7, 0), (0, 3e4))
                b = steel_member("HEB240", c, 275, 4000, -6e5, (0, 8e7, 0), (0, 6e4))
                self.assertTrue(a["passes"])
                self.assertGreater(b["utilisation"], 1.8 * a["utilisation"])
                self.assertFalse(a["release_authorized"])
                self.assertGreater(
                    steel_member("HEB240", c, 275, 8000, -3e5)["utilisation"],
                    steel_member("HEB240", c, 275, 3000, -3e5)["utilisation"],
                )
                if c != "IL":
                    r = concrete_beam(c, 300, 600, 30, 1e8, 8e4, 30, 420)
                    self.assertTrue(r["passes"])
                    self.assertFalse(
                        concrete_beam(c, 150, 300, 30, 9e8, 9e5, 30, 420)["passes"]
                        if c in ("BR", "NZ", "RU", "MX", "JP", "AU", "CN", "CA", "ZA")
                        else False
                    )

    def test_unsupported(self):
        with self.assertRaisesRegex(InputError, "No concrete equations"):
            concrete_beam("IL", 300, 600, 30, 1e8, 8e4, 30, 420)
        with self.assertRaises(InputError):
            steel_member("HEB240", "BR", 275, 4000, -1, duration="short")
        with self.assertRaises(InputError):
            basis("XX")
        with self.assertRaises(InputError):
            steel_member("SHS400X4", "RU", 345, 4000, -1e5)
        t = country_table()
        self.assertEqual(sum(t["steel_by_tier"].values()), 26)
        self.assertEqual(t["steel_by_tier"]["unconfirmed"], 3)
        self.assertEqual(t["concrete_by_tier"]["missing"], 1)

    def test_japan_published_example(self):
        # H300x150x6.5x9, F=235, 5 m: Bentley AIJ 2005 verification gives fc=40.57 and fb=74.45 MPa
        a = 46.78e-4
        rz = 0.03296
        s = dict(
            shape="I",
            h=0.3,
            b=0.15,
            tw=0.0065,
            tf=0.009,
            A=a,
            Iz=a * rz**2,
            Iy=480.7e-6 * 0.15,
            Wy=480.7e-6,
            Zy=542e-6,
            Wz=67.7e-6,
            Zz=105e-6,
            J=9.87e-8,
            Cw=a * rz**2 * 0.291**2 / 4,
            rolled=True,
        )
        c = steel_capacity(
            s, "AIJ2005", 235e6, 400e6, 2.05e11, [5 / math.sqrt(s["Iy"] / a), 5 / rz], 5.0, (1, 1), 1.0, False
        )[0]
        self.assertAlmostEqual(c["Ncz"] / a / 1e6, 40.57, delta=0.1)
        self.assertAlmostEqual(c["Mb"] / s["Wy"] / 1e6, 74.45, delta=0.2)
        self.assertAlmostEqual(cap("JP", 235, duration="short")["Ncz"] / cap("JP", 235)["Ncz"], 1.5, places=9)

    def test_columns_by_hand(self):
        q = 4 / RZ / math.pi * math.sqrt(345 / 2e5)
        N = A * 345e6
        for c, v in (
            ("BR", 0.658 ** (q * q) * N / 1.1),
            ("TW", 0.85 * math.exp(-0.419 * q * q) * N),
            ("MX", 0.9 * N * (1 + q**2.8) ** (-1 / 1.4)),
            ("ZA", 0.9 * N * (1 + q**2.68) ** (-1 / 1.34)),
        ):
            self.assertAlmostEqual(cap(c, 345)["Ncz"] / v, 1, places=9, msg=c)
        L = 14 / RZ / math.pi * math.sqrt(345 / 2e5)
        self.assertAlmostEqual(cap("BR", 345, 14000)["Ncz"], 0.877 / L**2 * N / 1.1, delta=1)
        self.assertAlmostEqual(cap("TW", 345, 14000)["Ncz"], 0.85 * 0.877 / L**2 * N, delta=1)

    def test_eurocode_stiffness(self):
        l = 4 / RZ / math.pi * math.sqrt(275 / 2.1e5)
        p = 0.5 * (1 + 0.49 * (l - 0.2) + l * l)
        self.assertAlmostEqual(cap("DE", 275)["Ncz"] / (A * 275e6 / (p + math.sqrt(p * p - l * l))), 1, delta=1e-6)

    def test_russian_curve(self):
        for c in "abc":
            v = [russian_phi(0.1 * i, c) for i in range(1, 90)]
            self.assertTrue(all(b <= a + 1e-12 for a, b in zip(v, v[1:])))
            self.assertEqual(v[0], 1.0)
            self.assertAlmostEqual(russian_phi(7, c), 7.6 / 49, places=9)
        d = 9.87 * (1 - 0.04 + 0.09 * 2) + 4
        self.assertAlmostEqual(russian_phi(2, "b"), 0.5 * (d - math.sqrt(d * d - 39.48 * 4)) / 4, places=12)

    def test_lateral_buckling(self):
        for c in ("BR", "TW", "MX", "RU", "JP", "NZ", "ZA"):
            with self.subTest(c):
                v = [
                    steel_member("IPE400", c, 275, L, 0, (0, 1e6, 0))["capacity_N_Nm"]["Mb"]
                    for L in range(1000, 16000, 750)
                ]
                self.assertTrue(all(b <= a * (1 + 1e-9) for a, b in zip(v, v[1:])))
                self.assertLess(v[-1], 0.4 * v[0])
                self.assertLess(max(abs(a - b) for a, b in zip(v, v[1:])), 0.16 * v[0])

    def test_slender_web_loses_area(self):
        s = section("IPE600")
        for c in ("AS4100", "CSAS16", "GB50017", "NBR8800", "SP16", "AIJ2005"):
            self.assertLess(effective_area(s, c, 2e11, 355e6), s["A"])
            self.assertEqual(effective_area(S, c, 2e11, 235e6), A)
        x = steel_member("IPE600", "AU", 355, 3000, -1.0)
        self.assertTrue(any("effective area" in n for n in x["notes"]))

    def test_minor_axis_amplification(self):
        r = steel_member("IPE300", "CA", 275, 5000, -2e5, (0, 0, 2e6))
        c = r["capacity_N_Nm"]
        s = section("IPE300")
        e = 0.9 * math.pi**2 * 2e11 * s["Iz"] / 25
        self.assertAlmostEqual(r["checks"]["interaction"], 2e5 / c["Ncz"] + 2e3 / c["Mz"] / (1 - 2e5 / e), places=9)

    def test_concrete_by_hand(self):
        d = 0.55 - 0.05
        for c, f, sf in (
            ("BR", 0.85 * 30 / 1.4, 500 / 1.15),
            ("NZ", 0.85 * 0.85 * 30, 0.85 * 500),
            ("MX", 0.9 * 0.85 * 30, 0.9 * 500),
        ):
            M = 0.2
            a = d - math.sqrt(d * d - 2 * M / (f * 0.3))
            if c in ("NZ", "MX"):
                self.assertAlmostEqual(
                    concrete_beam(c, 300, 550, 30, 2e8, 1e5, 30, 500)["result"]["tension_required_m2"],
                    M / (sf * (d - a / 2)),
                    places=9,
                )
            else:
                self.assertAlmostEqual(
                    concrete_beam(c, 300, 550, 30, 2e8, 1e5, 30, 500)["result"]["tension_required_m2"],
                    f * 0.3 * a / sf,
                    places=9,
                )
        r = concrete_beam("JP", 300, 550, 30, 6e7, 6e4, 24, 345)["result"]["tension_required_m2"]
        n = 15
        x = -n * r / 0.3 + math.sqrt((n * r / 0.3) ** 2 + 2 * n * r * d / 0.3)
        if r > 0.004 * 0.3 * d * 1.001:
            self.assertAlmostEqual(0.06 / (r * (d - x / 3)), 215, delta=0.01)


if __name__ == "__main__":
    unittest.main()
