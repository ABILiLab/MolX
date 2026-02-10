# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from fairseq.dataclass.configs import FairseqDataclass

import torch
from torch.nn import functional
from fairseq import metrics
from fairseq.criterions import FairseqCriterion, register_criterion
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
from molx.tasks.protac_prediction import setup_logger

logger = setup_logger(log_file="./ckpts/train.log")

@register_criterion("binary_logloss", dataclass=FairseqDataclass)
class GraphPredictionBinaryLogLoss(FairseqCriterion):
    """
    Implementation for the binary log loss used in molx model training.
    """

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        sample_size = sample["nsamples"]

        with torch.no_grad():
            natoms = sample["net_input"]["batched_data"]["x"].shape[1]

        logits = model(**sample["net_input"])
        logits = logits[:, 0, :]
        targets = model.get_targets(sample, [logits])
        preds = torch.where(torch.sigmoid(logits) < 0.5, 0, 1)

        logits_flatten = logits.reshape(-1)
        targets_flatten = targets[: logits.size(0)].reshape(-1)
        mask = ~torch.isnan(targets_flatten)
        loss = functional.binary_cross_entropy_with_logits(
            logits_flatten[mask].float(), targets_flatten[mask].float(), reduction="sum"
        )

        logging_output = {
            "loss": loss.data,
            "sample_size": torch.sum(mask.type(torch.int64)),
            "nsentences": sample_size,
            "ntokens": natoms,
            "ncorrect": (preds == targets[:preds.size(0)]).sum(),
        }
        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
        if len(logging_outputs) > 0 and "ncorrect" in logging_outputs[0]:
            ncorrect = sum(log.get("ncorrect", 0) for log in logging_outputs)
            metrics.log_scalar(
                "accuracy", 100.0 * ncorrect / sample_size, sample_size, round=1
            )

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True

@register_criterion("binary_logloss_protac", dataclass=FairseqDataclass)
class GraphPredictionBinaryLogLossProtac(FairseqCriterion):
    """
    Binary classification with 2-class logits (cross-entropy).
    """

    def forward(self, model, sample, reduce=True):
        sample_size = sample["nsamples"]

        with torch.no_grad():
            # Estimate number of nodes (for ntokens logging only)
            natoms = sample["net_input"]["batched_data"]["protac"]["x"].shape[1]

        # Forward pass — returns logits of shape [B, 2]
        logits, _ = model(**sample["net_input"])  # shape: [B, 2]

        targets = model.get_targets(sample, [logits])  # shape: [B]

        targets = targets.long()  # must be long for cross_entropy
        preds = torch.argmax(logits, dim=-1)  # shape: [B]

        # Cross-entropy loss expects class logits and class index targets
        loss = functional.cross_entropy(logits, targets, reduction="sum")

        logging_output = {
            "loss": loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": natoms,
            "ncorrect": (preds == targets).sum(),
        }

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 1) for log in logging_outputs)

        if sample_size > 0:
            metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
            if len(logging_outputs) > 0 and "ncorrect" in logging_outputs[0]:
                ncorrect = sum(log.get("ncorrect", 0) for log in logging_outputs)
                metrics.log_scalar(
                    "accuracy", 100.0 * ncorrect / sample_size, sample_size, round=1
                )
        else:
            metrics.log_scalar("loss", 0.0, 0, round=3)
            metrics.log_scalar(
                "accuracy", 0.0, 0, round=1
            )

        # logger.info(f'[Loss] loss={loss_sum / sample_size}')

        # # Compute classification metrics only if logits and targets are available
        if "logits" in logging_outputs[0] and "targets" in logging_outputs[0]:
            all_logits = torch.cat([log["logits"] for log in logging_outputs], dim=0)
            all_targets = torch.cat([log["targets"] for log in logging_outputs], dim=0)

            probs = torch.softmax(all_logits, dim=-1)[:, 1].numpy()
            preds = all_logits.argmax(dim=-1).numpy()
            targets = all_targets.numpy()

            try:
                auc = roc_auc_score(targets, probs)
            except ValueError:
                auc = float('nan')

            acc = accuracy_score(targets, preds)
            f1 = f1_score(targets, preds, zero_division=0)
            pre = precision_score(targets, preds, zero_division=0)
            rec = recall_score(targets, preds, zero_division=0)

            # logger.info(f"[Metrics] acc={acc:.4f}, auc={auc:.4f}, f1={f1:.4f}, precision={pre:.4f}, recall={rec:.4f}")

            # print('Validation metrics: ', {"AUC": auc, "Accuracy": acc, "F1": f1, "Precision": pre, "Recall": rec})

        # metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True

@register_criterion("binary_logloss_pcba", dataclass=FairseqDataclass)
class GraphPredictionBinaryLogLossPCBA(FairseqCriterion):
    """
    Binary classification with 2-class logits (cross-entropy).
    """

    def forward(self, model, sample, reduce=True):
        sample_size = sample["nsamples"]

        with torch.no_grad():
            # Estimate number of nodes (for ntokens logging only)
            natoms = sample["net_input"]["batched_data"]["molecule"]["x"].shape[1]

        # Forward pass — returns logits of shape [B, 2]
        logits = model(**sample["net_input"])  # shape: [B, 2]

        targets = model.get_targets(sample, [logits])  # shape: [B]

        targets = targets.long()  # must be long for cross_entropy
        preds = torch.argmax(logits, dim=-1)  # shape: [B]

        # Cross-entropy loss expects class logits and class index targets
        loss = functional.cross_entropy(logits, targets, reduction="sum")

        logging_output = {
            "loss": loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": natoms,
            "ncorrect": (preds == targets).sum(),
        }

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 1) for log in logging_outputs)

        if sample_size > 0:
            metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
            if len(logging_outputs) > 0 and "ncorrect" in logging_outputs[0]:
                ncorrect = sum(log.get("ncorrect", 0) for log in logging_outputs)
                metrics.log_scalar(
                    "accuracy", 100.0 * ncorrect / sample_size, sample_size, round=1
                )
        else:
            metrics.log_scalar("loss", 0.0, 0, round=3)
            metrics.log_scalar(
                "accuracy", 0.0, 0, round=1
            )

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True

@register_criterion("binary_logloss_adc", dataclass=FairseqDataclass)
class GraphPredictionBinaryLogLossPCBA(FairseqCriterion):
    """
    Binary classification with 2-class logits (cross-entropy).
    """

    def forward(self, model, sample, reduce=True):
        sample_size = sample["nsamples"]

        with torch.no_grad():
            # Estimate number of nodes (for ntokens logging only)
            natoms = sample["net_input"]["batched_data"]["payload"]["x"].shape[1]

        # Forward pass — returns logits of shape [B, 2]
        logits = model(**sample["net_input"])  # shape: [B, 2]

        targets = model.get_targets(sample, [logits])  # shape: [B]

        targets = targets.long()  # must be long for cross_entropy
        preds = torch.argmax(logits, dim=-1)  # shape: [B]

        # Cross-entropy loss expects class logits and class index targets
        loss = functional.cross_entropy(logits, targets, reduction="sum")

        logging_output = {
            "loss": loss.data,
            "sample_size": sample_size,
            "nsentences": sample_size,
            "ntokens": natoms,
            "ncorrect": (preds == targets).sum(),
        }

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 1) for log in logging_outputs)

        if sample_size > 0:
            metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
            if len(logging_outputs) > 0 and "ncorrect" in logging_outputs[0]:
                ncorrect = sum(log.get("ncorrect", 0) for log in logging_outputs)
                metrics.log_scalar(
                    "accuracy", 100.0 * ncorrect / sample_size, sample_size, round=1
                )
        else:
            metrics.log_scalar("loss", 0.0, 0, round=3)
            metrics.log_scalar(
                "accuracy", 0.0, 0, round=1
            )

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True

@register_criterion("binary_logloss_with_flag", dataclass=FairseqDataclass)
class GraphPredictionBinaryLogLossWithFlag(GraphPredictionBinaryLogLoss):
    """
    Implementation for the binary log loss used in molx model training.
    """

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        sample_size = sample["nsamples"]
        perturb = sample.get("perturb", None)

        batch_data = sample["net_input"]["batched_data"]["x"]
        with torch.no_grad():
            natoms = batch_data.shape[1]
        logits = model(**sample["net_input"], perturb=perturb)[:, 0, :]
        targets = model.get_targets(sample, [logits])
        preds = torch.where(torch.sigmoid(logits) < 0.5, 0, 1)
        
        logits_flatten = logits.reshape(-1)
        targets_flatten = targets[: logits.size(0)].reshape(-1)
        mask = ~torch.isnan(targets_flatten)
        loss = functional.binary_cross_entropy_with_logits(
            logits_flatten[mask].float(), targets_flatten[mask].float(), reduction="sum"
        )

        logging_output = {
            "loss": loss.data,
            "sample_size": logits.size(0),
            "nsentences": sample_size,
            "ntokens": natoms,
            "ncorrect": (preds == targets[:preds.size(0)]).sum(),
        }
        return loss, sample_size, logging_output
