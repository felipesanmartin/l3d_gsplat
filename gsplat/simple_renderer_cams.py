import json
import math
from argparse import ArgumentParser

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F

# from datasets.colmap import Parser
from gsplat.rendering import rasterization
from plyfile import PlyData
from scipy.interpolate import splev, splprep
from scipy.spatial.transform import Rotation as R, Slerp


def create_soft_trajectory(cam_params, num_points=120):
    """
    Given a list of camera parameters (with 'position' and 'rotation' keys),
    interpolate a smooth trajectory through the camera centers.
    Returns a list of interpolated camera extrinsics (rotation + position).
    """

    # idx = [0, 1, 2, 9, 13, 28, 25, 24, 15, 23, 21, 18, 16]
    # cam_params = [cam_params[i] for i in idx]
    # Extract camera centers and rotations
    centers = np.array([c["position"] for c in cam_params])  # shape: (N, 3)
    rotations = np.array([c["rotation"] for c in cam_params])  # shape: (N, 3, 3)
    if centers.shape[0] < 2:
        raise ValueError("Need at least two cameras to create a trajectory.")

    # Parameterize the points for spline
    tck, u = splprep(centers.T, s=2.0, per=False)
    u_fine = np.linspace(0, 1, num_points)
    interp_centers = np.stack(splev(u_fine, tck), axis=1)  # shape: (num_points, 3)

    # Interpolate rotations using SLERP (for simplicity, use nearest neighbor here)
    # For better results, use scipy.spatial.transform.Slerp if available
    key_rots = R.from_matrix(rotations)
    slerp = Slerp(u, key_rots)
    interp_rots = slerp(u_fine).as_matrix()  # shape: (num_points, 3, 3)

    # Build extrinsics: [R | t]
    extrinsics = []
    for R_mat, t_vec in zip(interp_rots, interp_centers):
        extr = np.eye(4)
        extr[:3, :3] = R_mat
        extr[:3, 3] = t_vec
        extrinsics.append(extr)
    return np.stack(extrinsics, axis=0)  # shape: (num_points, 4, 4)


def get_intrinsics(cam_param):
    width = cam_param["width"]
    height = cam_param["height"]
    fx = cam_param["fx"]
    fy = cam_param["fy"]

    K = np.array(
        [
            [fx, 0, width / 2],
            [0, fy, height / 2],
            [0, 0, 1],
        ]
    )
    return K


def load_cameras(json_path, device):
    cam_params = json.load(open(json_path))

    K = get_intrinsics(cam_params[0])
    imsize = (cam_params[0]["width"], cam_params[0]["height"])

    # Sort by camera ids in the
    cam_params = sorted(cam_params, key=lambda x: x["id"])

    bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
    w2c_mats = []
    for params in cam_params:
        T = np.array(params["position"]).reshape(3, 1)
        R = np.array(params["rotation"])
        w2c = np.concatenate([np.concatenate([R, T], 1), bottom], axis=0)

        w2c_mats.append(w2c)
    w2c_mats = torch.tensor(
        np.stack(w2c_mats), device=device, dtype=torch.float32
    )  # [C, 4, 4]
    K = torch.tensor(K, device=device, dtype=torch.float32).unsqueeze(0)  # [1, 3, 3]
    print(w2c_mats.shape)
    print(K.shape)

    return K, w2c_mats, imsize


def get_trajectory_cameras(json_path, num_points=120, device="cuda:0"):
    cam_params = json.load(open(json_path))
    # Sort by camera ids in the
    cam_params = sorted(cam_params, key=lambda x: x["id"])
    intrinsics = get_intrinsics(cam_params[0])
    imsize = (cam_params[0]["width"], cam_params[0]["height"])
    extrinsics = create_soft_trajectory(cam_params[95:120], num_points=num_points)
    intrinsics = torch.tensor(intrinsics, device=device, dtype=torch.float32).unsqueeze(
        0
    )  # [1, 3, 3]
    extrinsics = torch.tensor(
        extrinsics, device=device, dtype=torch.float32
    )  # [num_points, 4, 4]
    return intrinsics, extrinsics, imsize  # shape: (num_points, 4, 4)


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


def main(splats, output_path=None):

    K, w2c_mats, imsize = get_trajectory_cameras(
        "../gs_denoising_scripts/data/ktichen_cameras.json",
        num_points=81,
        device="cuda:0",
    )
    print("Rendering trajectory with", w2c_mats.shape[0], "frames.")
    # garden_cams = "/data1/datasets/garden/cameras.json"
    # kitchen_cams = "data/ktichen_cameras.json"
    # K, w2c_mats, imsize = load_cameras(kitchen_cams, device="cuda:0")
    # print("Rendering sequence with", w2c_mats.shape[0], "frames.")

    frames = []
    masks = []

    if output_path is not None:
        out = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (imsize[0], imsize[1])
        )

    frame_id = 0

    # cv2.namedWindow("render", cv2.WINDOW_NORMAL)

    for w2c in w2c_mats:

        c2w = torch.inverse(w2c)

        render_colors, render_alpha, _ = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=splats["scales"],
            opacities=splats["opacities"],
            colors=splats["colors"],
            viewmats=c2w.unsqueeze(0),  # [C, 4, 4]
            Ks=K,  # [C, 3, 3]
            width=imsize[0],
            height=imsize[1],
            packed=False,
            sh_degree=0,  # splats["sh_degree"],
            backgrounds=torch.ones(1, 3, device="cuda:0"),
        )

        render_colors = torch.clamp(render_colors, 0.0, 1.0)
        canvas = render_colors.squeeze(0).cpu().numpy()
        canvas = (canvas * 255).astype(np.uint8)
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

        print(frame_id)
        cv2.imshow("render", canvas)
        key = cv2.waitKey(5)
        if key == 27:  # ESC key to exit
            break

        if output_path is not None:
            out.write(canvas)

        frames.append(canvas)
        mask = render_alpha.squeeze(0).cpu().numpy()
        masks.append(cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB))
        frame_id += 1

    # Save camera params as a json file
    import json

    camera_params = {
        "intrinsics": K.squeeze(0).cpu().numpy().tolist(),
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
    splats_cylinder = load_splats(
        "../gs_denoising_scripts/data/cylinder_pose.ply", device="cuda:0"
    )
    splats_cylinder["colors"] = torch.ones_like(
        splats_cylinder["colors"]
    ) * torch.tensor([-10.0, 10.0, -10.0], device="cuda:0")
    # splats_cylinder["opacities"] = torch.ones_like(splats_cylinder["opacities"]) * 2

    # splats_mug = load_splats("data/modified_mug.ply", device="cuda:0")

    # # Get position offset for the mug
    # mug_mean = splats_mug["means"].mean(dim=0)

    # Move the cylinder to the mug position
    # splats_cylinder["means"] = splats_cylinder["means"] + mug_mean

    # Combine splats
    splats["means"] = torch.cat([splats["means"], splats_cylinder["means"]], dim=0)
    splats["quats"] = torch.cat([splats["quats"], splats_cylinder["quats"]], dim=0)
    splats["scales"] = torch.cat([splats["scales"], splats_cylinder["scales"]], dim=0)
    splats["opacities"] = torch.cat(
        [splats["opacities"], splats_cylinder["opacities"]], dim=0
    )
    splats["colors"] = torch.cat([splats["colors"], splats_cylinder["colors"]], dim=0)

    main(splats, output_path=args.output_path)


### EXAMPLE USAGE
# python simple_renderer.py --model_path chair.ply --output_path chair.gif
