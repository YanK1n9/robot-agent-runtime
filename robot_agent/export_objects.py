"""Export LIBERO's tabletop objects for the Isaac Lab backend: mesh, texture, collision boxes, rest pose.

Run in the LIBERO environment. The output derives from LIBERO's assets, so it is generated, not committed.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .sim import Scenario, World, configure_libero

TEXTURE = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure_libero()
    world = World(Scenario("libero_10", 0, 0))
    model, data = world._env.sim.model._model, world._env.sim.data._data
    for name, item in world._env.objects_dict.items():
        body = world._env.sim.model.body_name2id(item.root_body)
        geoms = np.flatnonzero(model.geom_bodyid == body)
        visual = [g for g in geoms if model.geom_type[g] == 7]
        solid = [g for g in geoms if model.geom_contype[g]]
        if len(visual) != 1 or any(model.geom_type[g] != 6 for g in solid):
            raise ValueError(f"{name} is not one mesh plus boxes")
        geom = visual[0]
        mesh = model.geom_dataid[geom]

        def part(start, count, values):
            return values[start[mesh]:start[mesh] + count[mesh]].copy()
        texture = model.mat_texid[model.geom_matid[geom]][1]
        height, width = model.tex_height[texture], model.tex_width[texture]
        first = model.tex_adr[texture]
        image = model.tex_data[first:first + 3 * height * width].reshape(height, width, 3)
        image = cv2.resize(image, (TEXTURE, TEXTURE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(args.output / f"{name}.png"), image[:, :, ::-1])
        np.savez_compressed(
            args.output / f"{name}.npz",
            vertices=part(model.mesh_vertadr, model.mesh_vertnum, model.mesh_vert),
            faces=part(model.mesh_faceadr, model.mesh_facenum, model.mesh_face),
            uv=part(model.mesh_texcoordadr, model.mesh_texcoordnum, model.mesh_texcoord),
            face_uv=part(model.mesh_faceadr, model.mesh_facenum, model.mesh_facetexcoord),
            mesh_position=model.geom_pos[geom], mesh_quaternion=model.geom_quat[geom],
            box_position=model.geom_pos[solid], box_quaternion=model.geom_quat[solid],
            box_half=model.geom_size[solid], friction=model.geom_friction[solid[0]],
            mass=model.body_mass[body], rest_quaternion=data.xquat[body])
        print(name, len(solid), "boxes", model.mesh_facenum[mesh], "triangles")


if __name__ == "__main__":
    main()
