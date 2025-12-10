import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import configs
import datasets
import utils


class FakeData(object):

    def __init__(self, obj_count, data_per_obj, height, width, series_length, dtype=torch.float32, device='cpu'):
        self.obj_count = obj_count
        self.data_per_obj = data_per_obj
        self.height = height
        self.width = width
        self.series_length = series_length
        self.dtype = dtype
        self.device = device
        self.zero_plane = utils.functional.get_pixelated_zero_plane(self.height, self.width, self.dtype, self.device)

    def get(self):
        utils.common.set_seed(time.time())
        source_data = []
        source_idx = []
        for idx_obj in range(self.obj_count):
            data = []
            for idx_data in range(1, self.data_per_obj + 1):
                length = np.random.randint(self.series_length[0], self.series_length[1])
                frame = torch.rand(length, self.height, self.width, dtype=self.dtype, device=self.device) * 256  # Image data
                dof = torch.randn(length - 1, 6, dtype=self.dtype, device=self.device)  # EM inter-frame dof data (ground truth)
                series = utils.functional.dof_to_series(self.zero_plane, dof.unsqueeze(0)).squeeze(0)
                imu_angle = torch.randn(length - 1, 3, dtype=self.dtype, device=self.device)  # preprocessed IMU angle data
                imu_accele = torch.randn(length, 3, dtype=self.dtype, device=self.device)  # preprocessed IMU acceleration data
                imu_dof = F.pad(imu_angle, (0, 3), 'constant', 0)
                imu_series = utils.functional.dof_to_series(self.zero_plane, imu_dof.unsqueeze(0)).squeeze(0)
                source = {
                    'frame': frame,
                    'series': series,
                    'dof': dof,
                    'imu_series': imu_series,
                    'imu_angle': imu_angle,
                    'imu_accele': imu_accele,
                }
                data.append(source)
                source_idx.append((idx_obj, idx_data))
            source_data.append(data)
        return source_data, source_idx


class IMUData(datasets.BaseDataset):

    @staticmethod
    def more(cfg):
        cfg.source.elements = cfg.source.width * cfg.source.height * cfg.source.channel
        cfg.paths.source = configs.env.getdir(cfg.paths.source)
        os.makedirs(cfg.paths.source, exist_ok=True)
        cfg.device = torch.device('cpu')
        return cfg

    def load(self):
        source_data_path = os.path.join(self.cfg.paths.source, self.__class__.__name__ + '_' + self.cfg.data_mode + '.npy')
        if os.path.exists(source_data_path):
            npy = np.load(source_data_path, allow_pickle=True)[()]
            source_data, self.source_idx = npy['data'], npy['idx']
        else:
            self.logger.info(f"Use fake data for {self.cfg.name} dataset.")
            fake_data = FakeData(
                obj_count=sum(self.cfg.train_test_range),
                data_per_obj=1,
                height=self.cfg.source.height,
                width=self.cfg.source.width,
                series_length=self.cfg.series_length,
                dtype=torch.float32,
                device=self.cfg.device
            )
            source_data, self.source_idx = fake_data.get()

        win_range = [1, 3]
        win_list = []
        similarity = {}
        for idx in range(win_range[0], win_range[1] + 1):
            for gap in range(self.cfg.frame_rate[0], self.cfg.frame_rate[1] + 1):
                win = idx * gap + 1
                if win not in win_list:
                    win_list.append(win)
        win_list = sorted(win_list)
        for idx_source in range(len(self.source_idx)):
            if idx_source not in similarity.keys():
                similarity[idx_source] = {}
            idx_obj, idx_data = self.source_idx[idx_source]
            frame = source_data[idx_obj][idx_data - 1]['frame']
            for idx_win in win_list:
                similarity[idx_source][idx_win] = utils.interpolation.sim(frame, win=idx_win, win_shape=(32, 32))

        return {'source': source_data, 'similarity': similarity}, len(self.source_idx)

    def preprocessing(self, tp):
        tp = tp.view(-1, 3, 3)
        pall = torch.cat([tp, 2 * tp[:, 0:1, :] - tp[:, 1:2, :], 2 * tp[:, 0:1, :] - tp[:, 2:3, :]], dim=1)
        min_loca = torch.min(pall.reshape(-1, 3), dim=0)[0]
        tp = tp - min_loca.unsqueeze(0).unsqueeze(0)
        td = utils.functional.series_to_dof(tp)
        tp = tp.view(-1, 9)
        return tp, td

    def __getitem__(self, index):
        idx_source = self.get_idx(index)
        idx_obj, idx_data = self.source_idx[idx_source]
        data = self.data['source'][idx_obj][idx_data - 1]
        similarity = self.data['similarity'][idx_source]

        source, series, imu_series, imu_accele = data['frame'], data['series'], data['imu_series'], data['imu_accele']
        info = torch.tensor([len(source)])

        flip = torch.rand(1)[0] > 0.5
        frame_rate = torch.randint(self.cfg.frame_rate[0], self.cfg.frame_rate[1] + 1, (1,))[0]
        if not flip:
            index_select = torch.arange(0, len(source), frame_rate.item(), dtype=torch.long, device=source.device)
        else:
            index_select = torch.arange(len(source) - 1, -1, -frame_rate.item(), dtype=torch.long, device=source.device)

        if len(index_select) >= self.cfg.series_length[0]:
            series_length = torch.randint(self.cfg.series_length[0], min(len(index_select), self.cfg.series_length[1]) + 1, (1,))[0]
            series_start = torch.randint(0, len(index_select) - series_length.item() + 1, (1,))[0]
        else:
            series_length, series_start = len(index_select), 0
        index_select = index_select[series_start:series_start + series_length]

        source = torch.index_select(source, 0, index_select)
        series = torch.index_select(series, 0, index_select)
        imu_series = torch.index_select(imu_series, 0, index_select)
        imu_accele = torch.index_select(imu_accele, 0, index_select)
        if flip:
            imu_accele = -imu_accele

        sim1 = similarity[frame_rate.item() * 1 + 1]
        index_select_1 = index_select[1::1] if flip else index_select[:-1:1]
        index_select_1 = index_select_1[index_select_1 < len(sim1)]
        sim1 = torch.index_select(sim1, 0, index_select_1)
        sim2 = similarity[frame_rate.item() * 2 + 1]
        index_select_2 = index_select[2::1] if flip else index_select[:-2:1]
        index_select_2 = index_select_2[index_select_2 < len(sim2)]
        sim2 = torch.index_select(sim2, 0, index_select_2)
        sim3 = similarity[frame_rate.item() * 3 + 1]
        index_select_3 = index_select[3::1] if flip else index_select[:-3:1]
        index_select_3 = index_select_3[index_select_3 < len(sim3)]
        sim3 = torch.index_select(sim3, 0, index_select_3)

        series, dof = self.preprocessing(series)
        imu_angle = self.preprocessing(imu_series)[1][:, 3:]

        source = source.unsqueeze(1)
        target = torch.cat([F.pad(dof, (0, 0, 0, 1)), series], dim=-1)

        source = source.type(torch.float32).to(self.cfg.device)
        target = target.type(torch.float32).to(self.cfg.device)
        imu_angle = imu_angle.type(torch.float32).to(self.cfg.device)
        imu_accele = imu_accele.type(torch.float32).to(self.cfg.device)
        imu_series = imu_series.type(torch.float32).to(self.cfg.device)
        sim1 = sim1.type(torch.float32).to(self.cfg.device)
        sim2 = sim2.type(torch.float32).to(self.cfg.device)
        sim3 = sim3.type(torch.float32).to(self.cfg.device)

        sample_dict = {
            'source': source, 'target': target,
            'imu_angle': imu_angle,
            'imu_accele': imu_accele,
            'imu_series': imu_series,
            'sim1': sim1,
            'sim2': sim2,
            'sim3': sim3,
            'flip': flip,
            'frame_rate': frame_rate,
            'series_start': series_start,
            'series_length': series_length,
            'info': info
        }

        return sample_dict, index
