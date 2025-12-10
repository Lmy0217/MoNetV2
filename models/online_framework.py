import os

import torch
import torch.nn.functional as F

import configs
import models
import utils


class Online_Framework(models.BaseModel):

    def __init__(self, cfg, data_cfg, run, **kwargs):
        super().__init__(cfg, data_cfg, run, **kwargs)
        self.backbone = models.online_backbone.Backbone(self.data_cfg.source.channel, self.data_cfg.target.elements - 9).to(self.device)
        self.backbone_start_weight = torch.load(configs.env.getdir(self.cfg.backbone_weight))
        self.backbone.load_state_dict(self.backbone_start_weight)

    def train(self, epoch_info, sample_dict):
        return {}

    def get_center(self, img_shape, win_shape, dtype, device):
        img_shape = torch.tensor(img_shape, dtype=dtype, device=device)
        win_shape = torch.tensor(win_shape, dtype=dtype, device=device)

        block_shape = img_shape // win_shape
        bias = (img_shape % win_shape) // 2
        center0 = win_shape / 2 - 0.5 + bias
        img_center = img_shape / 2 - 0.5

        center_idxs = [
            torch.arange(0, block_shape[0].item(), dtype=dtype, device=device),
            torch.arange(0, block_shape[1].item(), dtype=dtype, device=device),
        ]
        center_idxs = torch.meshgrid(center_idxs, indexing='ij')
        center_idxs = torch.stack(center_idxs, dim=-1)

        centers = center_idxs * win_shape + center0 - img_center

        return centers

    def interp_series(self, series, n):
        pose = utils.functional.series_to_pose(series.unsqueeze(0), angle_type='quaternion', start_with_zero_plane=False).squeeze(0)
        weight = torch.linspace(0, 1, n + 2, dtype=series.dtype, device=series.device)[1:-1]
        dist_interp = torch.einsum('ij,l->ilj', pose[:-1, :3], 1 - weight) + torch.einsum('ij,l->ilj', pose[1:, :3], weight)
        quat_interp = utils.functional.quaternion_slerp(pose[:-1, 3:], pose[1:, 3:], weight)
        pose_interp = torch.cat([dist_interp, quat_interp], dim=-1)
        pose_new = torch.cat([pose[:-1].unsqueeze(1), pose_interp], dim=1).view(-1, pose.shape[-1])
        pose_new = torch.cat([pose_new, pose[-1:]], dim=0)
        series_new = utils.functional.pose_to_series(series[0:1], pose_new.unsqueeze(0), angle_type='quaternion', start_with_zero_plane=False).squeeze(0)
        return series_new

    def dist_win(self, series, img_shape, win_shape, interp=0):
        old_dtype = series.dtype
        series = series.type(torch.float64)

        series_new = self.interp_series(series, n=interp) if interp > 0 else series
        matrix = utils.functional.series_to_matrix(series_new)

        if not hasattr(self, 'centers') or self.img_shape != img_shape or self.win_shape != win_shape:
            centers = self.get_center(img_shape=img_shape, win_shape=win_shape, dtype=series.dtype, device=series.device)
            centers = F.pad(centers, (0, 1), value=0)
            self.centers = centers
            self.img_shape = img_shape
            self.win_shape = win_shape
        centers = self.centers

        centers_trans = torch.einsum('tij,hwj->thwi', matrix[..., :3, :3], centers) + matrix[..., :3, 3].unsqueeze(-2).unsqueeze(-2)
        dist = torch.sqrt(torch.sum((centers_trans - centers) ** 2, dim=-1))
        dist = torch.sum(dist.view(-1, interp + 1, dist.shape[-2], dist.shape[-1]), dim=1)

        dist = dist.type(old_dtype)
        return dist

    def get_dist(self, series, eps=1e-20):
        dist = torch.sqrt(torch.sum((series[:, 0] - series[0:1, 0]) ** 2, dim=-1))

        p1p2 = series[0:1, 1:3, :] - series[0:1, 0:1, :]
        ax_x = p1p2[:, 1, :] - p1p2[:, 0, :]
        ax_x = F.normalize(ax_x, p=2.0, dim=-1, eps=eps)
        ax_y = -p1p2[:, 1, :] - p1p2[:, 0, :]
        ax_y = F.normalize(ax_y, p=2.0, dim=-1, eps=eps)
        ax_z = torch.cross(ax_x, ax_y, dim=-1)
        ax_z = F.normalize(ax_z, p=2.0, dim=-1, eps=eps)

        tenser_z = series[:, 0, :] - series[0:1, 0, :]
        tenser_z = F.normalize(tenser_z, p=2.0, dim=-1, eps=eps)

        cos = torch.sum(ax_z * tenser_z, dim=-1)
        cos = torch.where(cos >= 0, torch.ones_like(cos), -torch.ones_like(cos))

        dist = dist * cos
        return dist

    def bucket(self, dist):
        index = torch.argsort(dist, dim=0)
        diff = dist[1:] - dist[:-1]
        direct = torch.argwhere(diff[1:] * diff[:-1] < 0) + 1

        flag = torch.zeros_like(index)
        status = -1 if torch.argwhere(index == 0) < torch.argwhere(index == 1) else 1
        flag[0] = status + 1
        direct = [0, *direct, len(index)]
        for idx in range(1, len(direct)):
            status = (status + 1) % 4
            flag[direct[idx - 1] + 1: direct[idx]] = status
            if idx < len(direct) - 1:
                status = (status + 1) % 4
                flag[direct[idx]] = status

        loop_map = torch.zeros(len(direct) - 1, len(index), dtype=torch.bool, device=index.device)
        loop_map2 = torch.zeros_like(loop_map)
        loop_index = torch.zeros(len(direct) - 1, 2, dtype=torch.int, device=index.device)
        for idx in range(1, len(direct)):
            index_select = torch.argwhere((index >= direct[idx - 1]) & (index <= direct[idx]))
            loop_index[idx - 1, 0], loop_index[idx - 1, 1] = index_select[0], index_select[-1]
            loop_map[idx - 1, index_select] = True
            loop_map2[idx - 1, torch.min(index_select): torch.max(index_select) + 1] = True

        index_select, index_select2 = [], []
        for idx in range(loop_map2.shape[1]):
            map_index = torch.argwhere(loop_map2[:, idx])
            index_select.append(loop_map[torch.min(map_index), idx])
            index_select2.append(loop_map[torch.max(map_index), idx])
        index_select, index_select2 = torch.stack(index_select, dim=0), torch.stack(index_select2, dim=0)
        index_s, index_s2 = index[index_select], index[index_select2]

        return index_s, index_s2, flag

    def rearrange(self, real_source, accele, imu_series, index):
        real_source = real_source[:, index]
        real_input = torch.cat([real_source[:, :-1, ...], real_source[:, 1:, ...]], dim=2)
        index_flag = index[1:] - index[:-1]
        index_flag = torch.cat([index_flag, index_flag[-2:-1]], dim=-1)
        accele = accele[:, index] * index_flag.unsqueeze(0).unsqueeze(-1)
        imu_series = imu_series[:, index]
        angle = utils.functional.series_to_dof(imu_series.squeeze(0))[:, 3:].unsqueeze(0)
        gap = self.backbone(real_input, accele=accele[:, 1:-1], angle=angle)
        return gap

    def criterion(self, fake_target, accele=None, angle=None, imu_series=None, pairs=None, pairs_dict=None, sim=None, real_source=None, real_series=None):
        accele_norm = (accele / torch.mean(torch.abs(accele), dim=1, keepdim=True))[:, 1:-1]
        sim[0] = (sim[0] - torch.mean(sim[0])) / torch.std(sim[0])
        sim[1] = (sim[1] - torch.mean(sim[1])) / torch.std(sim[1])
        sim[2] = (sim[2] - torch.mean(sim[2])) / torch.std(sim[2])

        loss_dict = {}
        fake_dist, fake_angle = fake_target.split([3, self.data_cfg.target.elements - 12], dim=-1)
        fake_target = torch.cat([fake_target[..., :3], fake_target[..., 3:] / 100], dim=-1)

        fake_accele = utils.functional.accele_from_dof(fake_target.squeeze(0)).unsqueeze(0)
        fake_accele = fake_accele / torch.mean(torch.abs(fake_accele), dim=1, keepdim=True)
        loss_dict[f'MSS_accele'] = utils.metric.correlation_loss(accele_norm, fake_accele)
        loss_dict[f'MSS_angle'] = F.l1_loss(angle, fake_angle)

        for idx_pair in range(len(pairs)):
            fake_pair_dist, fake_pair_angle = pairs[idx_pair].split([3, self.data_cfg.target.elements - 12], dim=-1)
            pairs[idx_pair] = torch.cat([pairs[idx_pair][..., :3], pairs[idx_pair][..., 3:] / 100], dim=-1)

            if idx_pair > 0:
                for idx_split in range(len(pairs_dict[idx_pair - 1])):
                    fake_split_dist, fake_split_angle = pairs_dict[idx_pair - 1][idx_split].split([3, self.data_cfg.target.elements - 12], dim=-1)
                    loss_dict[f'SVC_dist_{idx_pair + 1}_{idx_split + 1}'] = F.l1_loss(fake_pair_dist, fake_split_dist)
                    loss_dict[f'SVC_angle_{idx_pair + 1}_{idx_split + 1}'] = F.l1_loss(fake_pair_angle, fake_split_angle)

            fs = utils.functional.dof_to_series(real_series[0:1, :, :], pairs[idx_pair]).squeeze(0)
            fdist = self.dist_win(fs, img_shape=(self.data_cfg.source.height, self.data_cfg.source.width), win_shape=(self.cfg.PMC_win[0], self.cfg.PMC_win[1]))
            fdist = (fdist - torch.mean(fdist)) / torch.std(fdist)
            loss_dict[f'PMC_{idx_pair}'] = F.l1_loss(fdist.unsqueeze(0), sim[idx_pair])

        fake_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake_target).squeeze(0)
        fake_sort_index1, fake_sort_index2, fake_sort_flag = self.bucket(self.get_dist(fake_series))

        for idx, fake_si in enumerate([fake_sort_index1, fake_sort_index2]):
            if len(fake_si) <= 3:
                continue
            fake_target_index = utils.functional.series_to_dof(fake_series[fake_si]).squeeze(0)
            fake_target_index = torch.cat([fake_target_index[..., :3], fake_target_index[..., 3:] * 100], dim=-1).unsqueeze(0)
            fake_target_rearrange = self.rearrange(real_source, accele, imu_series, fake_si)
            loss_dict[f'PAC_dist_{idx}'] = F.l1_loss(fake_target_rearrange[..., :3], fake_target_index[..., :3])
            loss_dict[f'PAC_angle_{idx}'] = F.l1_loss(fake_target_rearrange[..., 3:], fake_target_index[..., 3:])

        return loss_dict

    def pair(self, real_inputs, accele, angle, imu_series, window=3):
        gaps = self.backbone(real_inputs[0], accele=accele[:, 1:-1], angle=angle)
        pairs, pairs_dict = [gaps], []
        for idx in range(2, window + 1):
            gaps_split = real_inputs[idx - 1].new_zeros((*real_inputs[idx - 1].shape[:2], gaps.shape[-1]))
            for idj in range(idx):
                real_input_split = real_inputs[idx - 1][:, idj::idx]
                accele_split = accele[:, idj::idx]
                imu_series_split = imu_series[:, idj::idx]
                angle_split = utils.functional.series_to_dof(imu_series_split.squeeze(0))[:, 3:].unsqueeze(0)
                gaps_split[:, idj::idx] = self.backbone(real_input_split, accele=accele_split[:, 1:-1], angle=angle_split)
            pairs.append(gaps_split)
            pairs_dict.append([])
            for idx_split in range(idx - 1):
                idx_a, idx_b = idx_split + 1, idx - idx_split - 1
                pa, pb = pairs[idx_a - 1][:, :-idx_b], pairs[idx_b - 1][:, idx_a:]
                pa = torch.cat([pa[..., :3], pa[..., 3:] / 100], dim=-1)
                pb = torch.cat([pb[..., :3], pb[..., 3:] / 100], dim=-1)
                p = utils.functional.dof_multiply(pa, pb)
                p = torch.cat([p[..., :3], p[..., 3:] * 100], dim=-1)
                pairs_dict[-1].append(p)
        return gaps, pairs, pairs_dict

    def test_optimize(self, epoch_info, real_source, real_target, angle, accele, imu_series, sim, epoch):
        self.backbone.load_state_dict(self.backbone_start_weight)

        real_gaps = real_target[0, :-1, :-9]
        real_series = real_target[0, :, -9:].view(-1, 3, 3)

        value = {'real_source': real_source, 'angle': angle.clone(), 'accele': accele.clone(), 'imu_series': imu_series.clone(), 'real_gaps': real_gaps.clone(), 'real_series': real_series.clone()}

        real_input = torch.cat([real_source[:, :-1, ...], real_source[:, 1:, ...]], dim=2)
        real_input_pair2 = torch.cat([real_source[:, :-2, ...], real_source[:, 2:, ...]], dim=2)
        real_input_pair3 = torch.cat([real_source[:, :-3, ...], real_source[:, 3:, ...]], dim=2)
        real_inputs = [real_input, real_input_pair2, real_input_pair3]

        real_gaps[..., 3:] = real_gaps[..., 3:] * 100
        angle = angle * 100

        self.backbone.eval()
        fake2_gaps = self.backbone(real_input, accele=accele[:, 1:-1], angle=angle)
        fake2_gaps = fake2_gaps[0, :, :]
        fake2_gaps[:, 3:] /= 100
        fake2_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake2_gaps.unsqueeze(0)).squeeze(0)
        losses2 = utils.metric.get_metric(real_series, fake2_series)
        value['fake_gaps'] = [fake2_gaps]
        value['fake_series'] = [fake2_series]
        value['loss'] = [losses2]

        self.optimizer_r = torch.optim.Adam(self.backbone.parameters(), lr=self.run.lr, betas=self.run.betas)

        with torch.enable_grad():
            for idx in range(1, epoch + 1):
                self.backbone.train()
                self.optimizer_r.zero_grad()

                fgaps, pairs, pairs_dict = self.pair(real_inputs, accele=accele, angle=angle, imu_series=imu_series, window=len(real_inputs))

                losses = self.criterion(fgaps, accele=accele, angle=angle, imu_series=imu_series, pairs=pairs, pairs_dict=pairs_dict, sim=sim, real_source=real_source, real_series=real_series)
                loss = sum(losses.values())
                self.logger.info_scalars('Online Data {}/{} iter {}/{}\t', (epoch_info['index'].item() + 1, epoch_info['count_data'], idx, epoch), {'loss': loss, **losses})
                loss.backward()
                self.optimizer_r.step()
                torch.cuda.empty_cache()

                with torch.no_grad():
                    self.backbone.eval()
                    fake2_gaps = self.backbone(real_input, accele=accele[:, 1:-1], angle=angle)
                    fake2_gaps = fake2_gaps[0, :, :]
                    fake2_gaps[:, 3:] /= 100
                    fake2_series = utils.functional.dof_to_series(real_series[0:1, :, :], fake2_gaps.unsqueeze(0)).squeeze(0)
                    losses2 = utils.metric.get_metric(real_series, fake2_series)
                    value['fake_gaps'].append(fake2_gaps)
                    value['fake_series'].append(fake2_series)
                    value['loss'].append(losses2)

        self.backbone.eval()
        return value

    def test(self, epoch_info, sample_dict):
        if epoch_info['index'].item() < 0:
            return {}
        utils.common.set_seed(epoch_info['index'].item() * 42)
        real_source = sample_dict['source'].to(self.device)
        real_target = sample_dict['target'].to(self.device)
        angle = sample_dict['imu_angle'].to(self.device)
        accele = sample_dict['imu_accele'].to(self.device)
        imu_series = sample_dict['imu_series'].to(self.device)
        sim1 = sample_dict['sim1'].to(self.device)
        sim2 = sample_dict['sim2'].to(self.device)
        sim3 = sample_dict['sim3'].to(self.device)
        sim = [sim1, sim2, sim3]

        frame_rate = sample_dict['frame_rate']
        length = min(sample_dict['info'], real_source.shape[1])

        value = self.test_optimize(epoch_info, real_source, real_target, angle, accele, imu_series, sim=sim, epoch=self.run.ol_epochs)
        value['frame_rate'] = [frame_rate]
        value['length'] = [length]

        path = os.path.join(self.path, 'MoNetV2')
        if not os.path.exists(path):
            os.makedirs(path)
        source = value.pop('real_source')
        torch.save(source, os.path.join(path, 'source_' + str(epoch_info['index'].item()) + '.pth'))
        torch.save(value, os.path.join(path, 'value_' + str(epoch_info['index'].item()) + '.pth'))

        return {}
