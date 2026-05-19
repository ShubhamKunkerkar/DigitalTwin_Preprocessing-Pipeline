import sympy as sp
from physicsnemo.sympy_utils.pde import PDE

class AcousticDiffusionEquation(PDE):
    """
    Transient Acoustic Diffusion Equation for PINN-based time-varying noise modeling.
    Equation: w_t - D * (w_xx + w_yy + w_zz) + c * m * w - q = 0
    
    where:
    - w: Acoustic energy density (predicted by network)
    - q: Acoustic source term (predicted by network for inverse modeling)
    - D: Diffusion coefficient
    - c: Speed of sound
    - m: Air absorption coefficient
    - t: Time
    """
    def __init__(self, c=343.0, D=10.0, m=0.01):
        super().__init__()
        
        # Coordinates and Time
        x = sp.Symbol("x")
        y = sp.Symbol("y")
        z = sp.Symbol("z")
        t = sp.Symbol("t")
        
        # Network outputs
        w = sp.Function("w")(x, y, z, t) # Time-varying energy density
        q = sp.Function("q")(x, y, z, t) # Time-varying source distribution
        
        # Derivatives
        w_t = w.diff(t)
        w_x = w.diff(x)
        w_y = w.diff(y)
        w_z = w.diff(z)
        w_xx = w_x.diff(x)
        w_yy = w_y.diff(y)
        w_zz = w_z.diff(z)
        
        # Transient Acoustic Diffusion Equation
        ade = w_t - D * (w_xx + w_yy + w_zz) + c * m * w - q
        
        # Store equations in dictionary
        self.equations = {}
        self.equations["ade"] = ade
