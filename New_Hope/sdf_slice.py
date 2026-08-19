import numpy as np
import trimesh
from mesh_to_sdf import mesh_to_sdf
from PIL import Image
import tifffile


def create_sdf_slice(
    mesh_path,
    output_sdf_path,
    output_preview_path=None,
    z_value=2.25,
    pixel_density=100,
    border_pixels=50,
):
    """
    Creates a 2D Signed Distance Field (SDF) slice of a 3D mesh.

    Parameters
    ----------
    mesh_path : str
        Path to the STL/mesh file.

    output_sdf_path : str
        Path to save the actual float32 SDF.
        Recommended format: .tif

    output_preview_path : str or None
        Optional path to save an 8-bit visualization of the SDF.
        Example: .bmp

    z_value : float
        Z coordinate at which the mesh is sliced.

    pixel_density : float
        Number of pixels per world unit.

    border_pixels : int
        Number of additional pixels added to EACH side
        of the original bounding box.
    """

    # ==========================================================
    # 1. LOAD MESH
    # ==========================================================

    print(f"Loading mesh from {mesh_path}...")

    mesh = trimesh.load(mesh_path)

    print("Mesh loaded.")

    # ==========================================================
    # 2. GET ORIGINAL XY BOUNDING BOX
    # ==========================================================

    min_bounds, max_bounds = mesh.bounds

    min_x = min_bounds[0]
    min_y = min_bounds[1]

    max_x = max_bounds[0]
    max_y = max_bounds[1]

    original_width_units = max_x - min_x
    original_height_units = max_y - min_y

    print()
    print("Original bounding box:")
    print(f"X: {min_x:.4f} → {max_x:.4f}")
    print(f"Y: {min_y:.4f} → {max_y:.4f}")
    print(
        f"Size: "
        f"{original_width_units:.4f} × "
        f"{original_height_units:.4f} units"
    )

    # ==========================================================
    # 3. CONVERT BORDER PIXELS → WORLD UNITS
    # ==========================================================

    border_units = border_pixels / pixel_density

    print()
    print(f"Pixel density: {pixel_density} pixels/unit")
    print(f"Border: {border_pixels} pixels per side")
    print(f"Border: {border_units:.4f} world units per side")

    # ==========================================================
    # 4. EXPAND BOUNDING BOX
    # ==========================================================

    min_x -= border_units
    max_x += border_units

    min_y -= border_units
    max_y += border_units

    width_units = max_x - min_x
    height_units = max_y - min_y

    # ==========================================================
    # 5. CALCULATE IMAGE RESOLUTION
    # ==========================================================

    img_width = max(
        int(round(width_units * pixel_density)),
        1,
    )

    img_height = max(
        int(round(height_units * pixel_density)),
        1,
    )

    print()
    print("Expanded bounding box:")
    print(f"X: {min_x:.4f} → {max_x:.4f}")
    print(f"Y: {min_y:.4f} → {max_y:.4f}")

    print()
    print(
        f"Final physical size: "
        f"{width_units:.4f} × "
        f"{height_units:.4f} units"
    )

    print(
        f"Final image resolution: "
        f"{img_width} × {img_height} pixels"
    )

    # ==========================================================
    # 6. GENERATE 2D GRID
    # ==========================================================

    print()
    print("Generating query grid...")

    x_coords = np.linspace(
        min_x,
        max_x,
        img_width,
    )

    # Reverse Y because image coordinates start at the top
    y_coords = np.linspace(
        max_y,
        min_y,
        img_height,
    )

    xv, yv = np.meshgrid(
        x_coords,
        y_coords,
    )

    # Constant Z plane
    z_coords = np.full(
        xv.shape,
        z_value,
        dtype=np.float64,
    )

    # ==========================================================
    # 7. CREATE QUERY POINTS
    # ==========================================================

    query_points = np.stack(
        (
            xv.ravel(),
            yv.ravel(),
            z_coords.ravel(),
        ),
        axis=-1,
    )

    print(
        f"Query points: "
        f"{len(query_points):,}"
    )

    # ==========================================================
    # 8. COMPUTE SDF
    # ==========================================================

    print()
    print("Computing Signed Distance Field...")

    sdf_values = mesh_to_sdf(
        mesh,
        query_points,
        surface_point_method="sample",
        sign_method="normal",
    )

    # ==========================================================
    # 9. RESHAPE INTO IMAGE
    # ==========================================================

    sdf_grid = sdf_values.reshape(
        img_height,
        img_width,
    ).astype(np.float32)

    # ==========================================================
    # 10. PRINT SDF STATISTICS
    # ==========================================================

    print()
    print("SDF statistics:")

    print(f"Minimum: {sdf_grid.min():.6f}")
    print(f"Maximum: {sdf_grid.max():.6f}")
    print(f"Mean:    {sdf_grid.mean():.6f}")

    print(
        f"Negative pixels: "
        f"{np.sum(sdf_grid < 0):,}"
    )

    print(
        f"Positive pixels: "
        f"{np.sum(sdf_grid > 0):,}"
    )

    print(
        f"Zero pixels: "
        f"{np.sum(sdf_grid == 0):,}"
    )

    # ==========================================================
    # 11. SAVE ACTUAL FLOAT32 SDF
    # ==========================================================

    print()
    print(
        f"Saving float32 SDF to "
        f"{output_sdf_path}..."
    )

    tifffile.imwrite(
        output_sdf_path,
        sdf_grid,
        dtype=np.float32,
        compression=None,
        photometric="minisblack",
    )

    print("Float32 SDF saved successfully.")

    # ==========================================================
    # 12. OPTIONAL 8-BIT PREVIEW
    # ==========================================================

    if output_preview_path is not None:

        print()
        print("Generating 8-bit preview...")

        max_dist = np.max(
            np.abs(sdf_grid)
        )

        if max_dist > 0:
            normalized_sdf = (
                (sdf_grid / max_dist) + 1.0
            ) / 2.0

        else:
            normalized_sdf = np.zeros_like(
                sdf_grid
            )

        pixel_data = np.clip(
            normalized_sdf * 255.0,
            0,
            255,
        ).astype(np.uint8)

        preview = Image.fromarray(
            pixel_data,
            mode="L",
        )

        preview.save(
            output_preview_path
        )

        print(
            f"8-bit preview saved to "
            f"{output_preview_path}"
        )

    # ==========================================================
    # 13. RETURN METADATA
    # ==========================================================

    return {
        "mesh": mesh_path,
        "sdf_path": output_sdf_path,
        "preview_path": output_preview_path,
        "z_value": z_value,
        "pixel_density": pixel_density,
        "border_pixels": border_pixels,
        "border_world_units": border_units,
        "resolution": (
            img_width,
            img_height,
        ),
        "physical_size": (
            width_units,
            height_units,
        ),
        "sdf_min": float(sdf_grid.min()),
        "sdf_max": float(sdf_grid.max()),
    }


# ==============================================================
# EXECUTION
# ==============================================================

if __name__ == "__main__":

    # ----------------------------------------------------------
    # INPUT
    # ----------------------------------------------------------

    INPUT_MESH = "Twin_009.stl"

    # ----------------------------------------------------------
    # ACTUAL SDF
    #
    # This contains FLOAT32 signed distances.
    # ----------------------------------------------------------

    OUTPUT_SDF = "sdf_slice_z2.25.tif"

    # ----------------------------------------------------------
    # OPTIONAL VISUALIZATION
    #
    # This is ONLY for viewing.
    # Do NOT use this as the actual SDF for simulation.
    # ----------------------------------------------------------

    OUTPUT_PREVIEW = "sdf_slice_z2.25_preview.bmp"

    # ----------------------------------------------------------
    # Z SLICE
    # ----------------------------------------------------------

    Z_HEIGHT = 2.25

    # ----------------------------------------------------------
    # PIXEL DENSITY
    # ----------------------------------------------------------

    PIXEL_DENSITY = 25

    # ----------------------------------------------------------
    # BORDER
    #
    # Adds this many pixels to EACH side.
    #
    # 100 means:
    #
    #       100 px
    #    ┌───────────────┐
    # 100│     MESH      │100
    # px │               │ px
    #    └───────────────┘
    #       100 px
    # ----------------------------------------------------------

    BORDER_PIXELS = 128

    # ==========================================================
    # RUN
    # ==========================================================

    result = create_sdf_slice(
        mesh_path=INPUT_MESH,
        output_sdf_path=OUTPUT_SDF,
        output_preview_path=OUTPUT_PREVIEW,
        z_value=Z_HEIGHT,
        pixel_density=PIXEL_DENSITY,
        border_pixels=BORDER_PIXELS,
    )

    print()
    print("==========================================")
    print("SDF GENERATION COMPLETE")
    print("==========================================")

    for key, value in result.items():
        print(f"{key}: {value}")