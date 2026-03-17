# Copyright (c) 2023, Zikang Zhou. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from argparse import ArgumentParser
import time
import torch
torch.backends.mudnn.allow_tf32 = True
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies.ddp import DDPStrategy
from lightning.pytorch.utilities.rank_zero import rank_zero_info

from datamodules import ArgoverseV2DataModule
from predictors import QCNet


class ThroughputLogger(Callback):

    def __init__(self, every_n_steps: int) -> None:
        super().__init__()
        self.every_n_steps = max(1, every_n_steps)
        self._last_step = 0
        self._last_time = None

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._last_step = trainer.global_step
        self._last_time = time.perf_counter()

    def on_train_batch_end(self,
                           trainer: pl.Trainer,
                           pl_module: pl.LightningModule,
                           outputs,
                           batch,
                           batch_idx: int) -> None:
        if self._last_time is None:
            self._last_time = time.perf_counter()
            self._last_step = trainer.global_step
            return

        current_step = trainer.global_step
        step_delta = current_step - self._last_step
        if step_delta < self.every_n_steps:
            return

        now = time.perf_counter()
        elapsed = now - self._last_time
        if elapsed <= 0:
            elapsed = 1e-6

        per_device_bs = getattr(pl_module.hparams, 'train_batch_size', None)
        world_size = getattr(trainer, 'world_size', 1) or 1
        if per_device_bs is not None:
            sample_count = per_device_bs * world_size * step_delta
            samples_per_sec = sample_count / elapsed
            rank_zero_info(
                f"Throughput over last {step_delta} steps (global_step={current_step}): "
                f"{sample_count} samples in {elapsed:.2f}s -> {samples_per_sec:.2f} samples/s"
            )
        else:
            rank_zero_info(
                f"Elapsed {elapsed:.2f}s for {step_delta} steps (global_step={current_step})"
            )

        self._last_step = current_step
        self._last_time = now

if __name__ == '__main__':
    pl.seed_everything(2023, workers=True)

    parser = ArgumentParser()
    parser.add_argument('--root', type=str, required=True)
    parser.add_argument('--train_batch_size', type=int, required=True)
    parser.add_argument('--val_batch_size', type=int, required=True)
    parser.add_argument('--test_batch_size', type=int, required=True)
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--pin_memory', type=bool, default=True)
    parser.add_argument('--persistent_workers', type=bool, default=True)
    parser.add_argument('--train_raw_dir', type=str, default=None)
    parser.add_argument('--val_raw_dir', type=str, default=None)
    parser.add_argument('--test_raw_dir', type=str, default=None)
    parser.add_argument('--train_processed_dir', type=str, default=None)
    parser.add_argument('--val_processed_dir', type=str, default=None)
    parser.add_argument('--test_processed_dir', type=str, default=None)
    parser.add_argument('--accelerator', type=str, default='musa')
    parser.add_argument('--devices', type=int, required=True)
    parser.add_argument('--max_epochs', type=int, default=1)
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--throughput_log_steps', type=int, default=20)
    QCNet.add_model_specific_args(parser)
    args = parser.parse_args()

    model = QCNet(**vars(args))
    model = model.to(memory_format=torch.channels_last)
    datamodule = {
        'argoverse_v2': ArgoverseV2DataModule,
    }[args.dataset](**vars(args))
    model_checkpoint = ModelCheckpoint(monitor='val_minFDE', save_top_k=5, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    throughput_logger = ThroughputLogger(every_n_steps=args.throughput_log_steps)
    trainer = pl.Trainer(accelerator=args.accelerator, devices=args.devices,
                         strategy=DDPStrategy(find_unused_parameters=False, gradient_as_bucket_view=True),
                         callbacks=[model_checkpoint, lr_monitor, throughput_logger], max_epochs=args.max_epochs,
                         max_steps=args.max_steps)
    trainer.fit(model, datamodule)
