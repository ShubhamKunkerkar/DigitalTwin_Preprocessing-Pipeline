"""
Pixel <-> 3D world coordinate mapping for the SDF slice grid produced by
create_sdf_slice() (matches sdf_slice_z2_25.tif / Twin_009.stl).

Recap of how the grid is built in create_sdf_slice():
    x_coords = np.linspace(min_x, max_x, img_width)          # col 0 -> min_x, col W-1 -> max_x
    y_coords = np.linspace(max_y, min_y, img_height)          # row 0 -> max_y, row H-1 -> min_y (flipped)
    z = z_value                                                # constant, single slice

Because linspace is used, this is an affine map -> trivially invertible.
sdf_grid[row, col] is the SDF value at pixel_to_world(col, row).
"""

import numpy as np


class SDFGridMapper:
    def __init__(self, min_x, max_x, min_y, max_y, img_width, img_height, z_value):
        self.min_x, self.max_x = min_x, max_x
        self.min_y, self.max_y = min_y, max_y
        self.img_width, self.img_height = img_width, img_height
        self.z_value = z_value

    @classmethod
    def from_mesh(cls, mesh_path, z_value, pixel_density, border_pixels):
        """
        Recomputes the exact same expanded bounding box / resolution that
        create_sdf_slice() would build for this mesh + these params.
        Cheap (just mesh.bounds) -- no need to run mesh_to_sdf again.
        """
        import trimesh
        mesh = trimesh.load(mesh_path)
        min_b, max_b = mesh.bounds
        min_x, min_y = float(min_b[0]), float(min_b[1])
        max_x, max_y = float(max_b[0]), float(max_b[1])

        border_units = border_pixels / pixel_density
        min_x -= border_units; max_x += border_units
        min_y -= border_units; max_y += border_units

        img_width = max(int(round((max_x - min_x) * pixel_density)), 1)
        img_height = max(int(round((max_y - min_y) * pixel_density)), 1)

        return cls(min_x, max_x, min_y, max_y, img_width, img_height, z_value)

    # ---- pixel -> world -------------------------------------------------
    def pixel_to_world(self, col, row):
        """
        col, row: pixel coords, can be scalars or arrays, float ok (sub-pixel).
        col=0 -> min_x, col=W-1 -> max_x
        row=0 -> max_y, row=H-1 -> min_y  (row grows downward, y grows upward)
        Returns (x, y, z).
        """
        col = np.asarray(col, dtype=np.float64)
        row = np.asarray(row, dtype=np.float64)
        x = self.min_x + col * (self.max_x - self.min_x) / (self.img_width - 1)
        y = self.max_y - row * (self.max_y - self.min_y) / (self.img_height - 1)
        z = np.full_like(x, self.z_value, dtype=np.float64)
        return x, y, z

    # ---- world -> pixel -------------------------------------------------
    def world_to_pixel(self, x, y):
        """
        x, y: world coords (assumed to lie on/near the z=z_value slice plane).
        Returns (col, row) as floats -- round to int to index sdf_grid[row, col],
        or keep as floats if you want to bilinearly sample between pixels.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = (x - self.min_x) / (self.max_x - self.min_x) * (self.img_width - 1)
        row = (self.max_y - y) / (self.max_y - self.min_y) * (self.img_height - 1)
        return col, row

    def pixel_to_index(self, col, row):
        """Nearest-neighbour (row, col) int array index, clamped to valid range."""
        col_i = np.clip(np.round(col).astype(int), 0, self.img_width - 1)
        row_i = np.clip(np.round(row).astype(int), 0, self.img_height - 1)
        return row_i, col_i


_PATH_COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
]


def _overlay_paths_on_sdf_tif(csv_path, x_col, y_col, mapper, sdf_tif_path, tif_path,
                               group_col=None, line_width=3):
    """
    Re-reads csv_path FROM DISK (expects X/Y already in pixel space, i.e. this
    runs after convert_csv_xy_to_pixels has written the file), loads the SDF
    slice at sdf_tif_path, and burns the path(s) on top of it as a colored
    overlay on an 8-bit RGB TIF -- same normalization create_sdf_slice() uses
    for its own preview, so the floor plan reads cleanly in any viewer (a raw
    float32 value burned into the SDF itself gets crushed by auto-contrast).
    Each group in group_col gets its own color, cycling through _PATH_COLORS.
    """
    import pandas as pd
    import tifffile
    from PIL import Image, ImageDraw

    df = pd.read_csv(csv_path)  # fresh read of the just-saved, pixel-space CSV
    sdf = tifffile.imread(sdf_tif_path).astype(np.float32)
    assert sdf.shape == (mapper.img_height, mapper.img_width), "grid/tif shape mismatch"

    # grayscale background, same convention as create_sdf_slice()'s own preview
    max_dist = np.max(np.abs(sdf))
    gray = np.clip(((sdf / max_dist) + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8) if max_dist > 0 \
        else np.zeros_like(sdf, dtype=np.uint8)

    rgb = Image.fromarray(np.stack([gray, gray, gray], axis=-1), mode="RGB")
    draw = ImageDraw.Draw(rgb)

    groups = list(df.groupby(group_col)) if group_col else [(None, df)]
    for i, (_, g) in enumerate(groups):
        color = _PATH_COLORS[i % len(_PATH_COLORS)]
        pts = list(zip(g[x_col].tolist(), g[y_col].tolist()))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=line_width)
        else:
            for x, y in pts:
                r = max(line_width, 1)
                draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    tifffile.imwrite(tif_path, np.array(rgb, dtype=np.uint8))
    return tif_path


def convert_csv_xy_to_pixels(
    csv_path,
    mapper,
    output_path=None,
    x_col="X",
    y_col="Y",
    save_path_tif=False,
    path_tif_output=None,
    sdf_tif_path="sdf_slice_z2.25.tif",
    group_col=None,
    line_width=3,
):
    """
    Reusable for any CSV that has world-space x_col/y_col columns:
    reads csv_path, OVERWRITES x_col/y_col in place with pixel (col, row)
    float coordinates (via mapper.world_to_pixel), and saves the result.

    csv_path     : input CSV path.
    mapper       : an SDFGridMapper instance (defines the pixel space to convert into).
    output_path  : where to save the converted CSV. Defaults to csv_path (overwrite).
    x_col, y_col : names of the world-space columns to convert. After this call,
                   these same columns hold pixel col/row values instead.

    save_path_tif : bool, default False. Optional switch. If True, once the
                   CSV has been fully written to disk, this re-reads that CSV
                   from disk and burns the path(s) it contains on top of the
                   actual SDF slice (sdf_tif_path) as a colored RGB overlay,
                   saving a new TIF.
    path_tif_output : where to save that TIF. Defaults to
                   "<csv_path stem>_path_overlay.tif" if save_path_tif is True.
    sdf_tif_path : path to the SDF slice TIF to overlay onto (must match the
                   resolution mapper was built with).
    group_col    : column to group rows by before drawing connecting lines
                   (e.g. "source"), so multiple distinct paths merged into one
                   CSV don't get connected to each other, and each gets its
                   own color. None = one continuous path in row order.
    line_width   : line thickness in pixels for the rasterized path.

    Returns (csv_output_path, tif_output_path_or_None).
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    col, row = mapper.world_to_pixel(df[x_col].to_numpy(), df[y_col].to_numpy())
    df[x_col] = col
    df[y_col] = row

    out_path = output_path or csv_path
    df.to_csv(out_path, index=False)   # CSV edit fully committed to disk first

    tif_path = None
    if save_path_tif:
        import os
        tif_path = path_tif_output or f"{os.path.splitext(csv_path)[0]}_path_overlay.tif"
        # visualization step happens last, and reads the CSV back from disk
        _overlay_paths_on_sdf_tif(
            out_path, x_col, y_col, mapper, sdf_tif_path, tif_path,
            group_col=group_col, line_width=line_width,
        )

    return out_path, tif_path


if __name__ == "__main__":
    # Exact params used for Twin_009.stl / sdf_slice_z2_25.tif
    mapper = SDFGridMapper.from_mesh(
        mesh_path="Twin_009.stl",
        z_value=2.25,
        pixel_density=25,
        border_pixels=128,
    )
    print("grid size (W,H):", mapper.img_width, mapper.img_height)  # 3014 1451

    # pixel -> world
    x, y, z = mapper.pixel_to_world(col=1500, row=700)
    print(f"pixel (col=1500,row=700) -> world ({x:.4f}, {y:.4f}, {z:.2f})")

    # world -> pixel, and confirm it round-trips
    col, row = mapper.world_to_pixel(x, y)
    print(f"world -> pixel: col={col:.4f}, row={row:.4f}")

    # look up the actual SDF value at that pixel
    import tifffile
    sdf_grid = tifffile.imread("sdf_slice_z2.25.tif")
    r_i, c_i = mapper.pixel_to_index(col, row)
    print(f"sdf value at that pixel: {sdf_grid[r_i, c_i]:.4f}")

    # ---- convert a CSV's X/Y columns to pixel space, in place ----------
    # reuse this on any CSV with world-space X/Y columns:
    csv_out, tif_out = convert_csv_xy_to_pixels(
        csv_path="Output/Merged_All.csv",
        mapper=mapper,
        output_path="Output/Merged_All_pixel.csv",   # or None to overwrite the input file
        save_path_tif=True,                   # optional -- flip to False to skip
        path_tif_output="Output/Merged_All_paths.tif",
        sdf_tif_path="sdf_slice_z2.25.tif",
        group_col="source",                   # Merged_All.csv has 6 distinct paths change to None for bell info
    )
    print(f"wrote pixel-space X/Y to {csv_out}")
    print(f"wrote path-over-SDF overlay tif to {tif_out}")