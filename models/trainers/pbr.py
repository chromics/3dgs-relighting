import torch
from utils.graphics_utils import sample_incident_rays
import torch.nn.functional as F
import numpy as np

def GGX_specular(
        normal,
        pts2c,
        pts2l,
        roughness,
        fresnel
):
    L = F.normalize(pts2l, dim=-1)  # [nrays, nlights, 3]
    V = F.normalize(pts2c, dim=-1)  # [nrays, 3]
    H = F.normalize((L + V[:, None, :]) / 2.0, dim=-1)  # [nrays, nlights, 3]
    N = F.normalize(normal, dim=-1)  # [nrays, 3]

    NoV = torch.sum(V * N, dim=-1, keepdim=True)  # [nrays, 1]
    N = N * NoV.sign()  # [nrays, 3]

    NoL = torch.sum(N[:, None, :] * L, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1] TODO check broadcast
    NoV = torch.sum(N * V, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, 1]
    NoH = torch.sum(N[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1]
    VoH = torch.sum(V[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1]

    alpha = roughness * roughness  # [nrays, 3]
    alpha2 = alpha * alpha  # [nrays, 3]
    k = (alpha + 2 * roughness + 1.0) / 8.0
    FMi = ((-5.55473) * VoH - 6.98316) * VoH
    frac0 = fresnel + (1 - fresnel) * torch.pow(2.0, FMi)  # [nrays, nlights, 3]
    
    frac = frac0 * alpha2[:, None, :]  # [nrays, 1]
    nom0 = NoH * NoH * (alpha2[:, None, :] - 1) + 1

    nom1 = NoV * (1 - k) + k
    nom2 = NoL * (1 - k[:, None, :]) + k[:, None, :]
    nom = (4 * np.pi * nom0 * nom0 * nom1[:, None, :] * nom2).clamp_(1e-6, 4 * np.pi)
    spec = frac / nom
    return spec



### USING ###
def rendering_equation_lidar(base_color, roughness, normals, viewdirs, view_dists):
    normals = normals.detach()

    # Ensure viewdirs has shape (N, 1, 3) for broadcasting
    if viewdirs.dim() == 2:
        viewdirs = viewdirs[:, None, :]  # (N, 1, 3)

    # cos(theta) = n · omega_o
    n_d_i = (normals[:, None, :] * viewdirs).sum(-1, keepdim=True).clamp(min=1e-6)
    cos_theta = n_d_i
    cos2_theta = cos_theta ** 2

    # Diffuse term: fd = rho_lidar / pi
    f_d = base_color[:, None, :] / np.pi

    # Specular term from paper (special case of Cook-Torrance with wi = wo)
    # fs = F0 * tau^2 * min(1, 2*cos^2(theta)) / (4*pi*cos^2(theta)*(cos^2(theta)*(tau^2-1)+1)^2)
    tau = roughness[:, None, :]
    tau2 = tau ** 2
    F0 = 0.04

    numerator = F0 * tau2 * torch.clamp(2 * cos2_theta, max=1.0)
    denominator = 4 * np.pi * cos2_theta * (cos2_theta * (tau2 - 1) + 1) ** 2
    f_s = numerator / denominator.clamp(min=1e-6)

    # Full LiDAR intensity: I = (fd + fs) * cos(theta) / d^2  (Pe = 1 as per paper)
    pbr = ((f_d + f_s) * cos_theta).mean(dim=-2) / (view_dists ** 2)
    return pbr



### USING ###
def rendering_equation(base_color, roughness, normals, viewdirs,
                              incidents=None, direct_light_env_light=None,
                              incident_dirs=None, incident_areas=None, visibility_precompute=None,sample_num=24,sun_visibility=None,xyz=None,step=None):
    
    normals = normals.detach()
    # if incident_dirs is None:
    #     incident_dirs, incident_areas = sample_incident_rays(normals, True, sample_num)
    with_sun = True
    if with_sun: #else:
        sun_visibility = visibility_precompute[:,0,:]
        sun_direction = incident_dirs[:,0,:]
        incident_areas = incident_areas[:,1:,:]
        visibility_precompute = visibility_precompute[:,1:,:]
        incident_dirs = incident_dirs[:,1:,:]
    else:        
        sun_direction = direct_light_env_light.get_sun_direction()
        sun_direction = sun_direction[None,...].repeat(incident_dirs.shape[0],1)


    deg = int(np.sqrt(incidents.shape[1]) - 1)
    

    global_incident_lights = direct_light_env_light.direct_light(incident_dirs,step) #)

    # Allow learned sky_intensity to affect shading instead of hardcoding a constant.
    # If you need the old hardcoded warm-gray fallback, uncomment the next line:
    # global_incident_lights = torch.ones_like(global_incident_lights) * torch.tensor([200, 200, 180]).to(device=normals.device) / 255 * 1.5
    local_incident_lights = 0 #eval_sh(deg, incidents.transpose(1, 2).view(-1, 1, 3, (deg + 1) ** 2), incident_dirs).clamp_min(0)
    incident_visibility = visibility_precompute
    # incident_visibility[incident_visibility>0.5] = 1
    # incident_visibility[incident_visibility<=0.5] = 0
    global_incident_lights = global_incident_lights * incident_visibility
    incident_lights = global_incident_lights + local_incident_lights  

    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0)
    f_d = base_color[:, None] / np.pi
    f_s = 0 #GGX_specular(normals, viewdirs, incident_dirs, roughness, fresnel=0.04)

    transport = incident_lights * incident_areas * n_d_i  # （num_pts, num_sample, 3)
    

    specular = ((f_s) * transport).mean(dim=-2)
    pbr = ((f_d + f_s) * transport).mean(dim=-2)
    diffuse_light = transport.mean(dim=-2)

    if with_sun and (sun_visibility is not None):
        sun_visibility = sun_visibility.detach()
        #sun_visibility = torch.where(sun_visibility < 0.95, torch.tensor(0.0), sun_visibility)
        intensity = direct_light_env_light.sun_intensity[None,...].repeat(incident_dirs.shape[0],1) #* 0.5
        #intensity = torch.ones_like(intensity) *torch.tensor([255, 178, 102]).to(device=intensity.device) * 3 / 255 #* 3
        sun_light = (sun_direction * normals).sum(dim=-1)[...,None] * intensity * 3#torch.ones_like(intensity) * 3 # * 10
        sun_light = sun_light.clip(0,10)
        f_d_ = (base_color / np.pi)
        f_s_ = GGX_specular(normals, viewdirs, sun_direction.unsqueeze(-2).detach(), roughness, fresnel=0.04).squeeze(-2)
        incident_sun_light = (f_d_ + f_s_) * sun_light * 0.3 
        pbr = pbr + incident_sun_light * sun_visibility 

    pbr = pbr 

    extra_results = {
        "incident_dirs": incident_dirs,
        "incident_lights": incident_lights,
        "local_incident_lights": local_incident_lights,
        "global_incident_lights": global_incident_lights,
        #"incident_visibility": incident_visibility,
        "diffuse_light":  diffuse_light, #specular
        "specular": specular,
        "incident_sun_light": sun_light ,
    }

    return pbr, extra_results

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def compute_pseudo_normals_from_depth(depth, intrinsics, mask=None):
    """
    Derive pseudo normals from rendered depth (GI-GS Sec 4.1 / Appendix B).
    depth: (H, W) camera-space Z
    intrinsics: (3,3) tensor or dict with ['fx','fy','cx','cy']
    mask: (H, W) optional validity mask
    """
    device = depth.device
    dtype  = depth.dtype
    if depth.dim() == 3:
        depth = depth.squeeze(-1)
    H, W = depth.shape

    if isinstance(intrinsics, dict):
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
    else:
        if intrinsics.dim() == 3:
            intrinsics = intrinsics[0]
        fx, fy = intrinsics[0,0], intrinsics[1,1]
        cx, cy = intrinsics[0,2], intrinsics[1,2]

    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing='xy')

    z = depth
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    pts = torch.stack([x, y, z], dim=-1)

    pts_pad = F.pad(pts.permute(2,0,1), (1,1,1,1), mode='replicate').permute(1,2,0)

    p_c = pts_pad[1:-1, 1:-1]
    p_u = pts_pad[0:-2, 1:-1]
    p_d = pts_pad[2:  , 1:-1]
    p_l = pts_pad[1:-1, 0:-2]
    p_r = pts_pad[1:-1, 2:  ]

    dx = (p_r - p_l) / 2.0
    dy = (p_d - p_u) / 2.0

    normal = torch.cross(dx, dy, dim=-1)
    normal = F.normalize(normal, dim=-1)

    # face camera (positive Z in camera space)
    normal = torch.where(normal[..., 2:3] < 0, -normal, normal)

    if mask is not None:
        normal = normal * mask[1:-1, 1:-1, None]

    # pad back to original size so shapes match rendered_normal
    normal = F.pad(normal.permute(2,0,1), (1,1,1,1), mode='replicate').permute(1,2,0)
    return normal


def edge_aware_normal_tv_loss(normals, reference_image):
    """
    Edge-aware TV loss for normal maps (GI-GS / GS-IR).
    Smooths normals where RGB is flat; preserves edges at RGB boundaries.
    """
    # ensure same spatial size
    if reference_image.shape[-1] == 3:
        ref = reference_image
    else:
        ref = reference_image.permute(1,2,0) if reference_image.dim() == 3 else reference_image

    img_diff_h = torch.abs(ref[1:, :] - ref[:-1, :]).sum(dim=-1, keepdim=True)
    img_diff_w = torch.abs(ref[:, 1:] - ref[:, :-1]).sum(dim=-1, keepdim=True)

    weight_h = torch.exp(-img_diff_h)
    weight_w = torch.exp(-img_diff_w)

    normal_diff_h = (normals[1:, :] - normals[:-1, :]) ** 2
    normal_diff_w = (normals[:, 1:] - normals[:, :-1]) ** 2

    loss_h = (weight_h * normal_diff_h.sum(dim=-1, keepdim=True)).mean()
    loss_w = (weight_w * normal_diff_w.sum(dim=-1, keepdim=True)).mean()
    return loss_h + loss_w