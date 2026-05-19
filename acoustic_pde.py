import sympy as sp
from physicsnemo.sym.eq.pde import PDE


class AcousticDiffusionEquation(PDE):
    """
    Transient Acoustic Diffusion Equation for PINN-based time-varying noise modeling.

    Equation: w_t - D * (w_xx + w_yy + w_zz) + c * m * w - q = 0

    where:
        w : Acoustic energy density         (network output)
        q : Acoustic source term            (network output, inverse modeling)
        D : Diffusion coefficient           (scalar parameter)
        c : Speed of sound                  (scalar parameter, default 343 m/s)
        m : Air absorption coefficient      (scalar parameter, default 0.01)
        t : Time
    """

    def __init__(self, c=343.0, D=10.0, m=0.01):
        # Skip super().__init__() — the base class calls Variables() which is
        # undefined in this physicsnemo build. self.equations = {} is all it does.
        self.equations = {}

        # ── Coordinates & time ──────────────────────────────────────────────
        x = sp.Symbol("x")
        y = sp.Symbol("y")
        z = sp.Symbol("z")
        t = sp.Symbol("t")

        # ── Network output functions ─────────────────────────────────────────
        w = sp.Function("w")(x, y, z, t)   # acoustic energy density
        q = sp.Function("q")(x, y, z, t)   # source distribution

        # ── Partial derivatives of w ─────────────────────────────────────────
        w_t  = w.diff(t)
        w_xx = w.diff(x, 2)
        w_yy = w.diff(y, 2)
        w_zz = w.diff(z, 2)

        # ── Transient Acoustic Diffusion residual ────────────────────────────
        # w_t - D*(w_xx + w_yy + w_zz) + c*m*w - q = 0
        ade = w_t - D * (w_xx + w_yy + w_zz) + c * m * w - q

        self.equations["ade"] = ade