import math
from argparse import ArgumentParser

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from plyfile import PlyData


def load_splats(ply_path, device):

    plydata = PlyData.read(ply_path)
    splats = plydata.elements[0]

    means = torch.stack(
        (
            torch.tensor(splats["x"]),
            torch.tensor(splats["y"]),
            torch.tensor(splats["z"]),
        ),
        dim=1,
    ).to(device)

    quats = torch.stack(
        (
            torch.tensor(splats["rot_0"]),
            torch.tensor(splats["rot_1"]),
            torch.tensor(splats["rot_2"]),
            torch.tensor(splats["rot_3"]),
        ),
        dim=1,
    ).to(device)

    scales = torch.stack(
        (
            torch.tensor(splats["scale_0"]),
            torch.tensor(splats["scale_1"]),
            torch.tensor(splats["scale_2"]),
        ),
        dim=1,
    ).to(device)

    opacities = torch.tensor(splats["opacity"]).to(device)

    sh0 = (
        torch.stack(
            (
                torch.tensor(splats["f_dc_0"]),
                torch.tensor(splats["f_dc_1"]),
                torch.tensor(splats["f_dc_2"]),
            ),
            dim=1,
        )
        .to(device)
        .reshape(-1, 1, 3)
    )  # (N, 1, 3)

    extra_f_names = [p.name for p in splats.properties if p.name.startswith("f_rest_")]
    extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))

    if len(extra_f_names) % 3 != 0:
        raise ValueError("Number of SH channels is not a multiple of 3.")
    elif len(extra_f_names) == 0:
        shN = torch.empty((means.shape[0], 0, 3), device=device)
    else:
        shN = (
            torch.stack(
                [torch.tensor(splats[f]) for f in extra_f_names],
                dim=1,
            )
            .to(device)
            .reshape(-1, 3, len(extra_f_names) // 3)
            .permute(0, 2, 1)
        )  # (N, K, 3)

    quats = F.normalize(quats, p=2, dim=-1)
    scales = torch.exp(scales)
    opacities = torch.sigmoid(opacities)

    colors = torch.cat([sh0, shN], dim=-2)
    sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
    print("SH degree:", sh_degree)
    print("Number of Gaussians:", len(means))

    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "sh_degree": sh_degree,
    }


def get_world2cam(yaw, pitch):
    # Initial camera looking towards -Z, Y up, -90 degrees rotation on X axis
    R = np.array(
        [
            [1, 0, 0],
            [0, np.cos(np.radians(90)), -np.sin(np.radians(90))],
            [0, np.sin(np.radians(90)), np.cos(np.radians(90))],
        ]
    )

    t = np.array([0, 0.0, 3]).reshape(3, 1)

    yaw = yaw / 180 * (np.pi)
    perturb_cam = np.eye(3)
    perturb_cam[0, 0] = np.cos(yaw)
    perturb_cam[0, 2] = np.sin(yaw)
    perturb_cam[2, 0] = -np.sin(yaw)
    perturb_cam[2, 2] = np.cos(yaw)

    # Rotate around Y axis
    R = (perturb_cam @ R).astype(np.float32)

    # Rotate around X axis
    pitch = pitch / 180 * (np.pi)
    perturb_cam = np.eye(3)
    perturb_cam[1, 1] = np.cos(pitch)
    perturb_cam[1, 2] = -np.sin(pitch)
    perturb_cam[2, 1] = np.sin(pitch)
    perturb_cam[2, 2] = np.cos(pitch)

    R = (perturb_cam @ R).astype(np.float32)

    world2cam = torch.eye(4, device="cuda:0").unsqueeze(0)
    world2cam[0, :3, :3] = torch.tensor(R[:3, :3], device="cuda:0")
    world2cam[0, :3, 3] = torch.tensor(t, device="cuda:0").squeeze()
    return world2cam


def main(splats, output_path=None):

    splats["colors"] = torch.ones_like(splats["colors"]) * torch.tensor(
        [-10.0, 10.0, -10.0], device="cuda:0"
    )

    Ks = torch.tensor(
        [[900.0, 0, 832 // 2], [0, 900, 480 // 2], [0, 0, 1]], device="cuda:0"
    ).unsqueeze(0)

    frames = []
    masks = []

    if output_path is not None:
        out = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (832, 480)
        )

    w2c_mats = {}

    frame_id = 0
    for yaw in range(0, 360, 2):
        world2cam = get_world2cam(yaw, 0)
        w2c_mats[frame_id] = world2cam

        render_colors, render_alpha, _ = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=splats["scales"],
            opacities=splats["opacities"],
            colors=splats["colors"],
            viewmats=world2cam,  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=832,
            height=480,
            packed=False,
            sh_degree=0,  # splats["sh_degree"],
            backgrounds=torch.ones(1, 3, device="cuda:0"),
        )

        render_colors = torch.clamp(render_colors, 0.0, 1.0)
        canvas = render_colors.squeeze(0).cpu().numpy()
        canvas = (canvas * 255).astype(np.uint8)

        cv2.imshow("render", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        cv2.waitKey(10)

        if output_path is not None:
            out.write(canvas)

        frames.append(canvas)
        mask = render_alpha.squeeze(0).cpu().numpy()
        masks.append(cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB))
        frame_id += 1

    # Save camera params as a json file
    import json

    camera_params = {
        "intrinsics": Ks.squeeze(0).cpu().numpy().tolist(),
        "world_2_cam": {
            f"{i:03d}": w2c_mats[i].squeeze(0).cpu().numpy().tolist()
            for i in range(len(w2c_mats))
        },
    }
    with open(output_path.replace(".mp4", "_camera_params.json"), "w") as f:
        json.dump(camera_params, f, indent=4)

    if output_path is not None:
        out.release()
    # # Save as GIF using imageio
    # imageio.mimsave(
    #     output_path, frames, duration=1 / 30, loop=0
    # )  # duration in seconds per frame
    # # Save as GIF using imageio
    # imageio.mimsave(
    #     output_path.replace(".gif", "_masks.gif"), masks, duration=1 / 30, loop=0
    # )  # duration in seconds per frame


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to the model directory containing point cloud data.",
        required=True,
    )
    parser.add_argument(
        "--output_path",
        type=str,
        help="Path to the output directory for saving rendered images.",
        required=False,
    )

    args = parser.parse_args()

    splats = load_splats(args.model_path, device="cuda:0")

    main(splats, output_path=args.output_path)


### EXAMPLE USAGE
# python simple_renderer.py --model_path chair.ply --output_path chair.gif
