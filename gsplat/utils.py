import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from plyfile import PlyData
from sklearn.neighbors import NearestNeighbors
from torch import Tensor


def knn(x: Tensor, K: int = 4) -> Tensor:
    x_np = x.cpu().numpy()
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(x_np)
    distances, _ = model.kneighbors(x_np)
    return torch.from_numpy(distances).to(x)


def rgb_to_sh(rgb: Tensor) -> Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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

    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "sh_degree": sh_degree,
    }


def get_world2cam(yaw, pitch, z=1.5, device="cuda:0"):
    R = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])

    t = np.array([0, 0.0, z]).reshape(3, 1)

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

    world2cam = torch.eye(4, device=device).unsqueeze(0)
    world2cam[0, :3, :3] = torch.tensor(R[:3, :3], device=device)
    world2cam[0, :3, 3] = torch.tensor(t, device=device).squeeze()
    return world2cam


def render(splats, world2cam, Ks, width=512, height=512, device="cuda:0"):
    if world2cam.device != device:
        world2cam = world2cam.to(device)
    if Ks.device != device:
        Ks = Ks.to(device)
    render_colors, render_alphas, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"],
        opacities=splats["opacities"],
        colors=splats["colors"],
        viewmats=world2cam,  # [C, 4, 4]
        Ks=Ks,  # [C, 3, 3]
        width=width,
        height=height,
        packed=False,
        sh_degree=3,
        backgrounds=torch.ones(1, 3, device=device),
    )
    render_colors = torch.clamp(render_colors, 0.0, 1.0)
    canvas = render_colors.squeeze(0).cpu().numpy()
    canvas = (canvas * 255).astype(np.uint8)
    return canvas, render_alphas.squeeze(0).cpu().numpy()


def get_random_ply_file(dataset):
    data_root = f"/data1/hs_denoising/{dataset}/gsplat_results_full_res/"
    scenes = os.listdir(data_root)
    random_scene = np.random.choice(scenes)
    ply_path = os.path.join(data_root, random_scene, "ply", "point_cloud_9999.ply")
    if not os.path.exists(ply_path):
        ply_path = os.path.join(data_root, random_scene, "ply", "point_cloud_2499.ply")
        if not os.path.exists(ply_path):
            raise FileNotFoundError(f"No valid ply file found in {random_scene}")

    return ply_path
