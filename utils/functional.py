import numpy as np
import torch
import torch.nn.functional as F


def get_size(points, eps: float = 1e-20):
    old_dtype = points.dtype
    points = points.type(torch.float64)

    p1p2 = points[:, 1:3, :] - points[:, 0:1, :]
    height = p1p2[:, 0, :] + p1p2[:, 1, :]
    width = p1p2[:, 1, :] - p1p2[:, 0, :]
    height = torch.sqrt(torch.sum(height ** 2, dim=-1).clamp_min(eps))
    width = torch.sqrt(torch.sum(width ** 2, dim=-1).clamp_min(eps))

    height = height.type(old_dtype)
    width = width.type(old_dtype)
    return height, width


def get_pixelated_zero_plane(height, width, dtype, device):
    return torch.tensor([[
        [0.0, 0.0, 0.0],
        [-(width - 1) / 2, -(height - 1) / 2, 0.0],
        [(width - 1) / 2, -(height - 1) / 2, 0.0]
    ]], dtype=dtype, device=device)


def get_axis(series, eps=1e-20):
    p1p2 = series[:, 1:3, :] - series[:, 0:1, :]
    ax_x = p1p2[:, 1, :] - p1p2[:, 0, :]
    ax_x = F.normalize(ax_x, p=2.0, dim=-1, eps=eps)
    ax_y = -p1p2[:, 1, :] - p1p2[:, 0, :]
    ax_y = F.normalize(ax_y, p=2.0, dim=-1, eps=eps)
    ax_z = torch.cross(ax_x, ax_y, dim=-1)
    ax_z = F.normalize(ax_z, p=2.0, dim=-1, eps=eps)
    axis = torch.stack([ax_x, ax_y, ax_z], dim=1)
    return axis


def euler_from_matrix(matrix, eps=1e-6):
    i, j, k = 0, 1, 2
    M = matrix[:, :3, :3]

    cy = torch.sqrt(M[:, i, i] * M[:, i, i] + M[:, j, i] * M[:, j, i])
    ax = torch.atan2(M[:, k, j], M[:, k, k])
    ay = torch.atan2(-M[:, k, i], cy)
    az = torch.atan2(M[:, j, i], M[:, i, i])
    flag = cy <= eps
    ax2 = torch.atan2(-M[:, j, k], M[:, j, j])
    ax[flag, ...] = ax2[flag, ...]
    az[flag, ...] = 0

    a = torch.stack([ax, ay, az], dim=-1)
    return a


def euler_matrix(angle):
    i, j, k = 0, 1, 2
    ai, aj, ak = angle[:, 0], angle[:, 1], angle[:, 2]

    si, sj, sk = torch.sin(ai), torch.sin(aj), torch.sin(ak)
    ci, cj, ck = torch.cos(ai), torch.cos(aj), torch.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    M = torch.eye(4, dtype=ai.dtype, device=ai.device).unsqueeze(0).repeat(len(ai), 1, 1)
    M[:, i, i] = cj * ck
    M[:, i, j] = sj * sc - cs
    M[:, i, k] = sj * cc + ss
    M[:, j, i] = cj * sk
    M[:, j, j] = sj * ss + cc
    M[:, j, k] = sj * cs - sc
    M[:, k, i] = -sj
    M[:, k, j] = cj * si
    M[:, k, k] = cj * ci

    return M


def quaternion_matrix(quaternion, eps=1e-6):
    n = torch.bmm(quaternion.unsqueeze(1), quaternion.unsqueeze(2)).squeeze(2)

    q = quaternion * torch.sqrt(2.0 / n)
    q = torch.bmm(q.unsqueeze(2), q.unsqueeze(1))

    a = torch.stack([1.0 - q[:, 2, 2] - q[:, 3, 3], q[:, 1, 2] - q[:, 3, 0], q[:, 1, 3] + q[:, 2, 0]], dim=-1)
    b = torch.stack([q[:, 1, 2] + q[:, 3, 0], 1.0 - q[:, 1, 1] - q[:, 3, 3], q[:, 2, 3] - q[:, 1, 0]], dim=-1)
    c = torch.stack([q[:, 1, 3] - q[:, 2, 0], q[:, 2, 3] + q[:, 1, 0], 1.0 - q[:, 1, 1] - q[:, 2, 2]], dim=-1)
    matrix = torch.stack([a, b, c], dim=1)
    matrix = F.pad(matrix, (0, 1, 0, 1))
    matrix[:, 3, 3] = 1

    eye = torch.eye(4, dtype=quaternion.dtype, device=quaternion.device).unsqueeze(0).expand(len(n), 4, 4)
    flag = n.squeeze(1) < eps
    matrix[flag] = eye[flag]
    return matrix


def quaternion_from_matrix(matrix, isprecise=False):
    if isprecise:
        q = torch.empty(len(matrix), 4, dtype=matrix.dtype, device=matrix.device)
        t = torch.diagonal(matrix, dim1=-2, dim2=-1).sum(dim=-1)
        flag1 = t > matrix[:, 3, 3]
        q[flag1, 0] = t[flag1]
        q[flag1, 3] = matrix[flag1, 1, 0] - matrix[flag1, 0, 1]
        q[flag1, 2] = matrix[flag1, 0, 2] - matrix[flag1, 2, 0]
        q[flag1, 1] = matrix[flag1, 2, 1] - matrix[flag1, 1, 2]
        flag2 = ~flag1
        i = torch.zeros(len(t[flag2]), dtype=torch.long, device=matrix.device)
        j = i + 1
        k = j + 1
        flag2_1 = matrix[flag2, 1, 1] > matrix[flag2, 0, 0]
        i[flag2_1], j[flag2_1], k[flag2_1] = 1, 2, 0
        flag2_2 = matrix[flag2, 2, 2] > matrix[flag2, i, i]
        i[flag2_2], j[flag2_2], k[flag2_2] = 2, 0, 1
        t[flag2] = matrix[flag2, i, i] - (matrix[flag2, j, j] + matrix[flag2, k, k]) + matrix[flag2, 3, 3]
        q[flag2, i] = t[flag2]
        q[flag2, j] = matrix[flag2, i, j] + matrix[flag2, j, i]
        q[flag2, k] = matrix[flag2, k, i] + matrix[flag2, i, k]
        q[flag2, 3] = matrix[flag2, k, j] - matrix[flag2, j, k]
        q[flag2] = q[flag2][:, [3, 0, 1, 2]]
        q = q * 0.5 / torch.sqrt(t * matrix[:, 3, 3]).unsqueeze(-1)
    else:
        m00 = matrix[:, 0, 0]
        m01 = matrix[:, 0, 1]
        m02 = matrix[:, 0, 2]
        m10 = matrix[:, 1, 0]
        m11 = matrix[:, 1, 1]
        m12 = matrix[:, 1, 2]
        m20 = matrix[:, 2, 0]
        m21 = matrix[:, 2, 1]
        m22 = matrix[:, 2, 2]
        zeros = torch.zeros_like(m00)
        K = torch.stack([
            torch.stack([m00 - m11 - m22, zeros, zeros, zeros], dim=-1),
            torch.stack([m01 + m10, m11 - m00 - m22, zeros, zeros], dim=-1),
            torch.stack([m02 + m20, m12 + m21, m22 - m00 - m11, zeros], dim=-1),
            torch.stack([m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22], dim=-1)
        ], dim=1)
        K = K / 3.0
        w, V = torch.linalg.eigh(K.cpu())
        w, V = w.to(matrix.device), V.to(matrix.device)
        V = V[:, [3, 0, 1, 2]]
        q = V[torch.arange(len(V)), :, torch.argmax(w, dim=-1)]
    flag = q[:, 0] < 0.0
    q[flag] = -q[flag]
    return q


def affine_matrix_from_points(v0, v1):
    t0 = -torch.mean(v0, dim=-1)
    v0 = v0 + t0.unsqueeze(-1)
    t1 = -torch.mean(v1, dim=-1)
    v1 = v1 + t1.unsqueeze(-1)

    u, s, vh = torch.svd(torch.bmm(v1, v0.permute(0, 2, 1)).cpu())
    if u.device != v0.device:
        u, vh = torch.cat([u, vh], dim=-1).to(v0.device).split(3, dim=-1)
    vh = vh.permute(0, 2, 1)
    R = torch.bmm(u, vh)

    flag = torch.det(R) < 0.0
    out = u[:, :, 2:3] * (vh[:, 2:3, :] * 2.0)
    R[flag, ...] = R[flag, ...] - out[flag, ...]

    M = torch.cat([R, torch.sum(R * t0.unsqueeze(1), dim=-1, keepdim=True) - t1.unsqueeze(-1)], dim=-1)
    M = F.pad(M, [0, 0, 0, 1])
    M[:, -1, -1] = 1.0
    return M


def dof_multiply(dof1, dof2):
    old_dtype = dof1.dtype
    dof1 = dof1.type(torch.float64)
    dof2 = dof2.type(torch.float64)
    assert dof1.shape == dof2.shape

    shape = dof1.shape
    dof1 = dof1.view(-1, 6)
    dof2 = dof2.view(-1, 6)

    matrix1 = dof_to_matrix(dof1.unsqueeze(0)).squeeze(0)
    matrix2 = dof_to_matrix(dof2.unsqueeze(0)).squeeze(0)

    matrix = torch.bmm(matrix1, matrix2)
    dof = matrix_to_dof(matrix.unsqueeze(0)).squeeze(0)

    dof = dof.view(shape)
    dof = dof.type(old_dtype)
    return dof


def dof_to_matrix(dof):
    old_dtype = dof.dtype
    dof = dof.type(torch.float64)

    b, t, _ = dof.shape
    dof = dof.view(b * t, -1)
    matrix = euler_matrix(dof[:, 3:])
    matrix[:, :3, 3] = dof[:, :3]
    matrix = matrix.view(b, t, 4, 4)

    matrix = matrix.type(old_dtype)
    return matrix


def matrix_to_dof(matrix):
    old_type = matrix.dtype
    matrix = matrix.type(torch.float64)

    b, t, _, _ = matrix.shape
    matrix = matrix.view(b * t, 4, 4)
    angle = euler_from_matrix(matrix)
    dist = matrix[:, :3, 3]
    dof = torch.cat([dist, angle], dim=-1).view(b, t, -1)

    dof = dof.type(old_type)
    return dof


def series_to_dof(series):
    angle_mat = get_axis(series[:-1]).permute(0, 2, 1)
    angle_mat_inv = torch.inverse(angle_mat)

    p0p1 = torch.bmm(torch.cat([angle_mat_inv, angle_mat_inv], dim=0), torch.cat([series[:-1, :, :] - series[:-1, 0:1, :], series[1:, :, :] - series[:-1, 0:1, :]], dim=0).permute(0, 2, 1))
    trmat_ax_p0 = affine_matrix_from_points(p0p1[:len(angle_mat_inv)], p0p1[len(angle_mat_inv):])
    angle_ax_p0 = euler_from_matrix(trmat_ax_p0)

    dist_ax_p0_tr = trmat_ax_p0[:, :3, 3]

    dofs = torch.cat([dist_ax_p0_tr, angle_ax_p0], dim=-1)
    return dofs


def dof_to_series(start_point, dof):
    b, t, _ = dof.shape
    dof = dof.view(b * t, -1)
    matrix = euler_matrix(dof[:, 3:])
    matrix[:, :3, 3] = dof[:, :3]
    matrix = matrix.view(b, t, 4, 4)

    start_axis = get_axis(start_point).permute(0, 2, 1)
    start_matrix = torch.cat([start_axis, start_point[:, 0, :].unsqueeze(-1)], dim=-1)
    start_matrix = F.pad(start_matrix, (0, 0, 0, 1))
    start_matrix[:, 3, 3] = 1
    start_matrix_inv = torch.inverse(start_matrix)

    matrix_chain = [start_matrix]
    for idx in range(matrix.shape[1]):
        matrix_chain.append(torch.bmm(matrix_chain[-1], matrix[:, idx]))
    matrix_chain = torch.stack(matrix_chain, dim=1)

    start_point_4d = F.pad(start_point, (0, 1))
    start_point_4d[:, :, 3] = 1
    series = torch.einsum('btij,bjk,bkl->btil', matrix_chain, start_matrix_inv, start_point_4d.permute(0, 2, 1)).permute(0, 1, 3, 2)[..., :3]

    return series


def series_to_matrix(series):
    old_dtype = series.dtype
    series = series.type(torch.float64)

    angle_mat = get_axis(series[:-1]).permute(0, 2, 1)
    angle_mat_inv = torch.inverse(angle_mat)

    p0p1 = torch.bmm(torch.cat([angle_mat_inv, angle_mat_inv], dim=0), torch.cat([series[:-1, :, :] - series[:-1, 0:1, :], series[1:, :, :] - series[:-1, 0:1, :]], dim=0).permute(0, 2, 1))
    matrix = affine_matrix_from_points(p0p1[:len(angle_mat_inv)], p0p1[len(angle_mat_inv):])

    matrix = matrix.type(old_dtype)
    return matrix


def accele_from_dof(dof):
    matrix = euler_matrix(dof[:, 3:])
    matrix[:, :3, 3] = dof[:, :3]
    matrix_inv = torch.inverse(matrix)

    mat = matrix_inv[:-1] + matrix[1:] - 2 * torch.eye(4, dtype=dof.dtype, device=dof.device).unsqueeze(0)
    accele = mat[:, :3, 3]
    return accele


def series_to_pose(series, angle_type: str = 'Euler', start_with_zero_plane: bool = True):
    old_dtype = series.dtype
    series = series.type(torch.float64)
    assert angle_type in ['Euler', 'quaternion']

    b, n = series.shape[0], series.shape[1]
    series = series.view(b * n, 3, 3)
    matrix = get_axis(series).permute(0, 2, 1)

    if start_with_zero_plane:
        matrix = torch.cat([matrix, series[:, 0, :].unsqueeze(-1)], dim=-1)
        matrix = F.pad(matrix, (0, 0, 0, 1))
        matrix[:, 3, 3] = 1
        start_matrix_inv = torch.inverse(matrix.view(b, n, 4, 4)[:, 0])
        matrix = torch.einsum('bij,bnjk->bnik', start_matrix_inv, matrix.view(b, n, 4, 4)).reshape(b * n, 4, 4)
        series = matrix[:, :3, 3].unsqueeze(1)

    if angle_type == 'Euler':
        angle = euler_from_matrix(matrix)
    else:
        angle = quaternion_from_matrix(matrix)
    dist = series[:, 0, :]

    pose = torch.cat([dist, angle], dim=-1).view(b, n, -1)
    pose = pose.type(old_dtype)
    return pose


def pose_to_series(start_point, pose, angle_type: str = 'Euler', start_with_zero_plane: bool = True):
    old_type = start_point.dtype
    start_point = start_point.type(torch.float64)
    pose = pose.type(torch.float64)
    assert angle_type in ['Euler', 'quaternion']

    b, t, _ = pose.shape
    pose = pose.view(b * t, -1)
    if angle_type == 'Euler':
        matrix = euler_matrix(pose[:, 3:])
    else:
        matrix = quaternion_matrix(pose[:, 3:])
    matrix[:, :3, 3] = pose[:, :3]
    matrix = matrix.view(b, t, 4, 4)

    if not start_with_zero_plane:
        height, width = get_size(start_point)
        start_point = torch.zeros_like(start_point)
        start_point[:, 1, 0] = -width / 2
        start_point[:, 1, 1] = -height / 2
        start_point[:, 2, 0] = width / 2
        start_point[:, 2, 1] = -height / 2
    start_axis = get_axis(start_point).permute(0, 2, 1)
    start_matrix = torch.cat([start_axis, start_point[:, 0, :].unsqueeze(-1)], dim=-1)
    start_matrix = F.pad(start_matrix, (0, 0, 0, 1))
    start_matrix[:, 3, 3] = 1
    start_matrix_inv = torch.inverse(start_matrix)

    matrix_chain = torch.einsum('bij,bnjk->bnik', start_matrix, matrix)

    start_point_4d = F.pad(start_point, (0, 1))
    start_point_4d[:, :, 3] = 1
    series = torch.einsum('btij,bjk,bkl->btil', matrix_chain, start_matrix_inv, start_point_4d.permute(0, 2, 1)).permute(0, 1, 3, 2)[..., :3]

    series = series.type(old_type)
    return series


def unit_vector(quaternion):
    quaternion = F.normalize(quaternion, p=2.0, dim=-1)
    return quaternion


def quaternion_slerp(quat0, quat1, fraction, spin: int = 0, shortestpath: bool = True, eps: float = 1e-20):
    q0 = unit_vector(quat0[..., :4]).unsqueeze(1).repeat(1, fraction.shape[-1], 1)
    q1 = unit_vector(quat1[..., :4]).unsqueeze(1).repeat(1, fraction.shape[-1], 1)
    if fraction.ndim == 1:
        fraction = fraction.unsqueeze(0).expand(q0.shape[0], -1)
    quat_out = torch.zeros(q0.shape[0], fraction.shape[-1], 4, dtype=q0.dtype, device=q0.device)

    flag0 = fraction == 0.0
    quat_out[flag0] = q0[flag0]
    flag1 = fraction == 1.0
    quat_out[flag1] = q0[flag1]

    d = torch.sum(q0 * q1, dim=-1)
    flag2 = torch.abs(torch.abs(d) - 1.0) < eps
    quat_out[flag2] = q0[flag2]

    if shortestpath:
        flag3 = d < 0.0
        d = torch.where(flag3, -d, d)
        q1 = torch.where(flag3.unsqueeze(-1), -q1, q1)

    angle = torch.acos(d.clamp_(-1.0 + eps, 1.0 - eps)) + spin * np.pi
    flag4 = torch.abs(angle) < eps
    quat_out[flag4] = q0[flag4]

    flag5 = ~(flag0 | flag1 | flag2 | flag4)
    isin = 1.0 / torch.sin(angle[flag5])
    fraction_flag5, angle_flag5 = fraction[flag5], angle[flag5]
    quat_out[flag5] = (q0[flag5] * torch.sin((1.0 - fraction_flag5) * angle_flag5).unsqueeze(-1) + q1[flag5] * torch.sin(fraction_flag5 * angle_flag5).unsqueeze(-1)) * isin.unsqueeze(-1)

    return quat_out
