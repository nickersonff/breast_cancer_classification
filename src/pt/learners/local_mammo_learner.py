# Copyright 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from torch.utils.tensorboard import SummaryWriter

from pt.metrics.metrics_mammo import MetricsTracker
from pt.models.model_factory import ModelFactory


class MammoLearner:
    def __init__(
        self,
        train_loader,
        val_loader,
        aggregation_epochs: int = 1,
        lr: float = 1e-4,
        batch_size: int = 64,
        architecture: str = "resnet",
        conf: Dict = None,
    ):

        super().__init__()
        # trainer init happens at the very beginning, only the basic info regarding the trainer is set here
        # the actual run has not started at this point
        # self.datalist = datalist
        self.aggregation_epochs = aggregation_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.best_metric = 0.0
        self.num_classes = 0
        # Epoch counter
        self.epoch_global = 0
        self.roc_values = []
        self.acc_values = []
        self.arch = architecture
        self.log = logging.getLogger(__name__)
        self.config = conf

        # The following objects will be build in `initialize()`
        self.writer = None
        self.device = None
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.sched = None

    def save_model(self, name="local_model.pt"):
        # save model
        model_weights = self.model.state_dict()
        save_dict = {"model_weights": model_weights, "epoch": self.epoch_global}
        model_path = os.path.join(self.config["io_dirs"].get("save_model_dir"), name)
        torch.save(save_dict, model_path)  # change path

    def build_model(self):
        self.model = ModelFactory.create_model(
            architecture=self.arch, num_classes=self.num_classes
        )

    def build_optimizer(self):
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0,
        )

    def initialize(self):

        self.writer = SummaryWriter()

        layout = {
            "Analysis": {
                "loss": ["Multiline", ["train_loss", "val_loss"]],
                "accuracy": ["Multiline", ["train_acc", "val_acc"]],
            },
        }
        self.writer.add_custom_scalars(layout)

        self.num_classes = self.config["hyperparameters"].get("num_classes", 2)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        logging.info(f"Finished initializing")

    def get_lr(self, optimizer):
        for param_group in optimizer.param_groups:
            return param_group["lr"]

    #             predicted = self.model(inputs_cc, inputs_mlo)
    #             total_loss = self.criterion(predicted, labels)
    #             predicted = (predicted > threshold).float()

    #             self.optimizer.zero_grad()
    #             total_loss.backward()
    #             self.optimizer.step()

    #             running_loss += total_loss.item()
    #             total += labels.size(0)
    #             preds = torch.argmax(predicted, dim=1)
    #             correct += (preds == labels).sum().item()

    #             # Record & update learning rate
    #             lrs.append(self.get_lr(self.optimizer))
    #             avg_loss += total_loss.item()

    #         self.writer.add_scalar(
    #             "lr", self.get_lr(self.optimizer), epoch + 1)

    #         self.writer.add_scalar(
    #             "train_loss", avg_loss / len(self.train_loader), self.epoch_global)

    #         self.writer.add_scalar(
    #             "train_acc", correct/float(total), self.epoch_global)

    #         acc, kappa, roc, val_loss = self.local_valid_multiview(self.val_loader)

    #         self.sched.step(val_loss)

    #         if len(self.acc_values) == 0:
    #             self.save_model()
    #         elif acc >= max(self.acc_values):
    #             self.save_model()
    #         self.roc_values.append(roc)
    #         self.acc_values.append(acc)
    #         self.writer.add_scalar("val_acc", acc, self.epoch_global)
    #         self.writer.add_scalar("val_kappa", kappa, self.epoch_global)
    def train_multiview(self):

        self.criterion = torch.nn.CrossEntropyLoss()
        self.build_model()
        self.model = self.model.to(self.device)
        self.build_optimizer()
        self.criterion = self.criterion.to(self.device)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, "min", patience=20
        )

        threshold = self.config["hyperparameters"].get("threshold", 0.5)
        for epoch in range(self.aggregation_epochs):
            self.model.train()
            self.epoch_global = epoch + 1
            logging.info(
                f"Local epoch: {epoch + 1}/{self.aggregation_epochs} (lr={self.lr})",
            )
            running_loss = 0.0
            lrs = []
            avg_loss = 0.0
            correct, total = 0, 0
            for i, (inputs_cc, inputs_mlo, labels) in enumerate(self.train_loader):
                inputs_cc = inputs_cc.float().to(self.device)
                inputs_mlo = inputs_mlo.float().to(self.device)
                labels = labels.long().to(self.device)
                labels = labels.unsqueeze(1)
                labels = labels.view(-1).long()
                predicted = self.model(inputs_cc, inputs_mlo)
                total_loss = self.criterion(predicted, labels)
                predicted = (predicted > threshold).float()

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

                running_loss += total_loss.item()
                total += labels.size(0)
                preds = torch.argmax(predicted, dim=1)
                correct += (preds == labels).sum().item()

                # Record & update learning rate
                lrs.append(self.get_lr(self.optimizer))
                avg_loss += total_loss.item()

            self.writer.add_scalar("lr", self.get_lr(self.optimizer), epoch + 1)

            self.writer.add_scalar(
                "train_loss", avg_loss / len(self.train_loader), self.epoch_global
            )

            self.writer.add_scalar(
                "train_acc", correct / float(total), self.epoch_global
            )

            acc, kappa, roc, val_loss = self.local_valid_multiview(self.val_loader)

            self.sched.step(val_loss)

            if len(self.acc_values) == 0 or acc >= max(self.acc_values):
                self.save_model()
            self.roc_values.append(roc)
            self.acc_values.append(acc)
            self.writer.add_scalar("val_acc", acc, self.epoch_global)
            self.writer.add_scalar("val_kappa", kappa, self.epoch_global)

    def train(self):
        self.criterion = torch.nn.CrossEntropyLoss()
        self.build_model()
        self.model = self.model.to(self.device)
        self.build_optimizer()
        self.criterion = self.criterion.to(self.device)
        # Set up one-cycle learning rate scheduler
        self.sched = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            self.lr,
            epochs=self.aggregation_epochs,
            steps_per_epoch=len(self.train_loader),
        )

        for epoch in range(self.aggregation_epochs):
            self.model.train()
            self.epoch_global = epoch + 1
            lrs = []
            logging.info(
                f"Local epoch: {epoch + 1}/{self.aggregation_epochs} (lr={self.lr})",
            )
            avg_loss = 0.0
            correct, total = 0, 0
            for batch_idx, (images, labels) in enumerate(self.train_loader):
                inputs, labels = (
                    images.to(self.device),
                    labels.to(self.device),
                )

                # zero the parameter gradients
                self.optimizer.zero_grad()

                # forward + backward + optimize
                outputs = self.model(inputs)
                # att, raw, outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                loss.backward()

                # Gradient Clipping for VGG-16
                if self.arch == "vgg":
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.optimizer.step()

                # Record & update learning rate
                lrs.append(self.get_lr(self.optimizer))
                self.sched.step()
                avg_loss += loss.item()

                _, _pred_label = torch.max(outputs.data, 1)
                _labels = labels
                total += inputs.data.size()[0]
                correct += (_pred_label == _labels.data).sum().item()

            self.writer.add_scalar("lr", self.get_lr(self.optimizer), epoch + 1)

            self.writer.add_scalar(
                "train_loss", avg_loss / len(self.train_loader), self.epoch_global
            )

            self.writer.add_scalar(
                "train_acc", correct / float(total), self.epoch_global
            )

            acc, kappa, roc = self.local_valid(self.val_loader)

            if len(self.acc_values) == 0 or acc >= max(self.acc_values):
                self.save_model()
            self.roc_values.append(roc)
            self.acc_values.append(acc)
            self.writer.add_scalar("val_acc", acc, self.epoch_global)
            self.writer.add_scalar("val_kappa", kappa, self.epoch_global)

    def local_valid(self, valid_loader, return_probs_only=False, is_final=False):
        if not valid_loader:
            return None
        self.model.eval()

        # Instancia o rastreador de métricas
        tracker = MetricsTracker(num_classes=self.num_classes)
        val_avg_loss = 0.0

        with torch.no_grad():
            for batch in valid_loader:
                if len(batch) == 3:
                    images_cc, images_mlo, labels = batch
                    inputs_cc = images_cc.to(self.device)
                    inputs_mlo = images_mlo.to(self.device)
                    outputs = self.model(inputs_cc, inputs_mlo)
                    metric_images = images_cc
                else:
                    images, labels = batch
                    inputs = images.to(self.device)
                    outputs = self.model(inputs)
                    metric_images = images
                lbls = labels.to(self.device).long()

                validation_loss = self.criterion(outputs, lbls)
                val_avg_loss += validation_loss.item()

                outputs_soft = torch.softmax(outputs, dim=1)
                probs = outputs_soft.detach().cpu().numpy()
                _, _pred_label = torch.max(outputs_soft.data, 1)

                # Atualiza os dados no tracker
                tracker.update(metric_images, labels, probs, _pred_label)

        # Loga a loss média no TensorBoard
        self.writer.add_scalar(
            "val_loss", (val_avg_loss / len(valid_loader)), self.epoch_global
        )

        if return_probs_only:
            return tracker.return_probs

        # Computa e exibe as métricas
        metrics = tracker.compute_metrics()
        tracker.print_report(metrics)

        if is_final:
            tracker.plot_final_reports(self.roc_values, self.acc_values)

        # Retorna os valores principais para o fluxo de salvamento do learner
        roc_val = metrics.get("roc_auc", 0.0)
        return metrics["acc"], metrics["kappa"], roc_val

    def local_valid_multiview(
        self, valid_loader, return_probs_only: bool = False, is_final: bool = False
    ):
        if not valid_loader:
            return None
        self.model.eval()

        # Instancia o rastreador de métricas
        tracker = MetricsTracker(num_classes=self.num_classes)
        val_avg_loss = 0.0

        with torch.no_grad():
            for batch_idx, (inputs_cc, inputs_mlo, label) in enumerate(valid_loader):
                inputs_cc, inputs_mlo, labels = (
                    inputs_cc.float().to(self.device),
                    inputs_mlo.float().to(self.device),
                    label.float().to(self.device),
                )

                labels = labels.view(-1).long()

                outputs = self.model(inputs_cc, inputs_mlo)

                validation_loss = self.criterion(outputs, labels)
                val_avg_loss += validation_loss.item()

                outputs_soft = torch.softmax(outputs, dim=1)
                probs = outputs_soft.detach().cpu().numpy()
                _, _pred_label = torch.max(outputs_soft.data, 1)

                # Atualiza os dados no tracker
                tracker.update(inputs_cc, labels, probs, _pred_label)

        val_loss = val_avg_loss / len(valid_loader)
        # Loga a loss média no TensorBoard
        self.writer.add_scalar("val_loss", val_loss, self.epoch_global)

        if return_probs_only:
            return tracker.return_probs

        # Computa e exibe as métricas
        metrics = tracker.compute_metrics()
        tracker.print_report(metrics)

        if is_final:
            tracker.plot_final_reports(self.roc_values, self.acc_values)

        # Retorna os valores principais para o fluxo de salvamento do learner
        roc_val = metrics.get("roc_auc", 0.0)
        return metrics["acc"], metrics["kappa"], roc_val, val_loss
