"""Produce the tiles that will appear in the web app."""

import json
import multiprocessing
import os
import subprocess  # nosec
import tempfile

import shapely
import tqdm
from rslearn.utils.mp import star_imap_unordered
from upath import UPath

from olmoearth_projects.utils.fs import copy_file

# Size of a GLAD pixel in degrees. Event polygons are extracted from the GLAD tiles,
# which are in WGS84 at this resolution, so the event GeoJSONs (also WGS84) can be
# simplified in units of GLAD pixels.
GLAD_PIXEL_DEGREES = 1e-4


def simplify_for_tiles(geometry: dict) -> dict:
    """Simplify an event polygon (GeoJSON geometry in WGS84) for the web app tiles.

    The tolerance is 5% of min(height, width) of the polygon, capped at 3 GLAD
    pixels, and small polygons (tolerance under 1 pixel) are kept as is. This way we
    preserve very small events exactly, while greatly simplifying large events.

    Args:
        geometry: the GeoJSON geometry dict.

    Returns:
        the simplified GeoJSON geometry dict.
    """
    shp = shapely.geometry.shape(geometry)
    min_side = min(shp.bounds[2] - shp.bounds[0], shp.bounds[3] - shp.bounds[1])
    tolerance = min(min_side / 20, 3 * GLAD_PIXEL_DEGREES)
    # Allow for floating point error in degrees, e.g. a 20-pixel side should give a
    # tolerance of exactly 1 pixel.
    if tolerance < GLAD_PIXEL_DEGREES * (1 - 1e-6):
        return geometry
    return shapely.geometry.mapping(shapely.simplify(shp, tolerance=tolerance))


def make_tiles(workers: int, in_fname: str, gcs_ds_root: str) -> None:
    """Produce the vector tiles that will appear in the web app.

    Args:
        workers: number of workers to use for copying tile images to GCS.
        in_fname: the input GeoJSON filename.
        gcs_ds_root: the directory on GCS to store the tiles.
    """
    dst_upath = UPath(gcs_ds_root)

    # Add a tippecanoe dict to the GeoJSON features that tells tippecanoe to put the
    # forest loss events for each driver category into a separate layer.
    # Here we also remove properties we don't need in the tiles (we keep
    # monoculture_category, set on events from before the hierarchy model, and
    # driver_leaf since the web app styles its monoculture and driver leaf layers by
    # them, but drop the probabilities and Level 1/2 nodes since they are only needed
    # on the per-event GeoJSON files). And rename oe_start_time to date which is used
    # for time filter in the web app. The polygons are also simplified here, since the
    # event GeoJSONs keep the full (smoothed but not simplified) outline.
    with UPath(in_fname).open() as f:
        fc = json.load(f)

    for feat in fc["features"]:
        feat["geometry"] = simplify_for_tiles(feat["geometry"])
        # Add tippecanoe dict, it goes on the Feature itself, not in the properties.
        # We need to add this dict so that's why we don't use GeojsonVectorFormat.
        feat["tippecanoe"] = {
            "layer": feat["properties"]["category"],
        }
        # Web app expects the date property.
        feat["properties"]["date"] = feat["properties"]["oe_start_time"]
        for prop_name in [
            "pre_assets",
            "post_assets",
            "category",
            "probs",
            "monoculture_probs",
            "driver_probs",
            "driver_level1",
            "driver_level2",
            "oe_start_time",
            "oe_end_time",
            "country",
            "center_pixel",
            "tif_fname",
        ]:
            if prop_name not in feat["properties"]:
                continue
            del feat["properties"][prop_name]

    with tempfile.TemporaryDirectory() as tmp_dir:
        local_fname = UPath(tmp_dir) / "tmp.geojson"
        with local_fname.open("w") as f:
            json.dump(fc, f)

        # Apply tippecanoe to convert the GeoJSON into a set of vector tiles.
        local_tile_dir = os.path.join(tmp_dir, "tiles")
        subprocess.check_call(
            [
                "tippecanoe",
                # Set maximum zoom level to 12.
                "-z12",
                # Write to directory.
                "-e",
                local_tile_dir,
                # Need no compression in the tile files to work with Leaflet.js.
                "--no-tile-compression",
                # Drop the smaller polygons in coarser zoom levels.
                "--drop-smallest-as-needed",
                # Keep tiles under 200 KB. The default is 500 KB, but this makes the
                # web app sort of sluggish.
                "--maximum-tile-bytes=200000",
                local_fname,
            ]
        )  # nosec

        # Copy to GCS from which we serve the tiles.
        src_fnames = UPath(local_tile_dir).glob("*/*/*.pbf")
        copy_jobs = []
        for src_fname in src_fnames:
            dst_fname = (
                dst_upath
                / src_fname.parents[1].name
                / src_fname.parents[0].name
                / src_fname.name
            )
            copy_jobs.append(
                dict(
                    src_fname=src_fname,
                    dst_fname=dst_fname,
                )
            )

        p = multiprocessing.Pool(workers)
        outputs = star_imap_unordered(p, copy_file, copy_jobs)
        for _ in tqdm.tqdm(outputs, total=len(copy_jobs)):
            pass
        p.close()
