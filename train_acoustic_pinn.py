import torch
from physicsnemo.sym.geometry.tessellation import Tessellation
from physicsnemo.sym.models.fully_connected import FullyConnectedArch
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.domain.constraint import PointwiseBoundaryConstraint, PointwiseInteriorConstraint, PointwiseConstraint
from physicsnemo.sym.domain.validator import PointwiseValidator
from physicsnemo.sym.solver import Solver
from physicsnemo.sym.key import Key

from acoustic_pde import AcousticDiffusionEquation
from data_loader import load_transient_data

def run_training():
    # 1. Define PDE
    # We solve for w (energy density), q (source map), and m (absorption field)
    # So the network will predict all three.
    ade = AcousticDiffusionEquation(c=343.0, D=10.0)
    
    # 2. Define Neural Network architectures
    # We use a single network to predict w, q, and m
    acoustic_net = FullyConnectedArch(
        input_keys=[Key("x"), Key("y"), Key("z"), Key("t")],
        output_keys=[Key("w"), Key("q"), Key("m")],
        layer_size=256,
        nr_layers=4
    )
    
    nodes = ade.make_nodes() + [acoustic_net.make_node(name="acoustic_network")]
    
    # 3. Define Domain / Geometry
    domain = Domain()
    
    # Load 3D model STL
    stl_path = "Twin_006.stl"
    room_mesh = Tessellation.from_stl(stl_path, airtight=False)
    
    import sympy as sp
    x, y, z, t = sp.Symbol('x'), sp.Symbol('y'), sp.Symbol('z'), sp.Symbol('t')
    
    # 4. Interior Constraint (PDE Loss)
    # Enforce the ADE inside the room geometry over time
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=room_mesh,
        outvar={"ade": 0},
        batch_size=4096,
        bounds={x: (-50, 50), y: (-50, 50), z: (0, 10)}, # Spatial bounds
        parameterization={t: (0, 3600)} # Temporal bounds (e.g. 1 hour max duration)
    )
    domain.add_constraint(interior, "Interior")
    
    # 5. Data Constraint (Inverse Problem Loss)
    # Enforce the predicted 'w' matches the measured values at specific locations and times
    invar_data, outvar_data = load_transient_data(target_band=1000)
    data_constraint = PointwiseConstraint.from_numpy(
        nodes=nodes,
        invar=invar_data,
        outvar=outvar_data,
        batch_size=len(invar_data["x"])
    )
    domain.add_constraint(data_constraint, "Data_Constraints")
    
    # 6. Set up Solver
    slv = Solver(
        cfg={}, # Load default configuration (Hydra)
        domain=domain
    )
    
    # Start training
    slv.solve()

if __name__ == "__main__":
    import hydra
    from physicsnemo.sym.hydra import to_absolute_path, instantiate_arch, ModulusConfig
    
    @hydra.main(version_base="1.2", config_path="conf", config_name="config")
    def main(cfg: ModulusConfig):
        # We wrap in hydra just for the correct context, but in practice 
        # Modulus requires a config.yaml for hyperparameters. 
        # For this script we will bypass hydra for a simpler standalone example if possible.
        pass
        
    run_training()
