import sympy as sp
from physicsnemo.sym.eq.pde import PDE

class AcousticDiffusionEquation2D(PDE):
    """
    2D Transient Acoustic Diffusion Equation for time-varying noise modeling.
    Works for a specific Z-plane cross-section.
    
    PDE: w_t - D * (w_xx + w_yy) + c * m * w - q = 0
    Wall Boundary: D * (w_x*n_x + w_y*n_y) + (c * alpha / 4) * w = 0
    """
    def __init__(self, c=343.0, D=10.0, m=0.01, alpha=0.15):
        super().__init__()
        self.equations = {}

        # ── Coordinates, time, and normals ─────────────────────────────
        x = sp.Symbol("x")
        y = sp.Symbol("y")
        t = sp.Symbol("t")
        n_x = sp.Symbol("n_x")
        n_y = sp.Symbol("n_y")

        # ── Network output functions ───────────────────────────────────
        w = sp.Function("w")(x, y, t)   # acoustic energy density
        q = sp.Function("q")(x, y, t)   # source distribution

        # ── Derivatives ────────────────────────────────────────────────
        w_t  = w.diff(t)
        w_x  = w.diff(x)
        w_y  = w.diff(y)
        w_xx = w.diff(x, 2)
        w_yy = w.diff(y, 2)

        # ── Equations ──────────────────────────────────────────────────
        # 1. Interior PDE
        ade_2d = w_t - D * (w_xx + w_yy) + c * m * w - q
        
        # 2. Wall Boundary Condition (Robin Condition for Absorption)
        # alpha is the absorption coefficient of the wall
        wall_absorption = D * (w_x * n_x + w_y * n_y) + (c * alpha / 4.0) * w

        self.equations["ade_2d"] = ade_2d
        self.equations["wall_absorption"] = wall_absorption