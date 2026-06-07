import numpy as np
import argparse, time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, classification_report
from transformers import get_linear_schedule_with_warmup
import torch.nn.functional as F
import pickle as pk
import datetime
import os
import random
import torch.nn as nn
import json
import math

from model import Transformer_Based_Model, MaskedKLDivLoss, MaskedNLLLoss, TestModel
from dataset import *


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def sanitize_name(name):
    valid_chars = []
    for ch in name:
        if ch.isalnum() or ch in ('-', '_', '.'):
            valid_chars.append(ch)
        else:
            valid_chars.append('-')
    return ''.join(valid_chars).strip('-')


def build_experiment_name(args):
    tags = []
    tags.append('cl' if args.use_contrastive else 'no-cl')
    if args.use_contrastive:
        tags.append(args.contrastive_mode)
    tags.append('mb' if args.use_memory_bank else 'no-mb')
    tags.append('mkd' if args.use_mutual_kd else 'no-mkd')
    tags.append('drgd' if args.use_decoupled_kd else 'no-drgd')
    tags.append('shift' if args.use_speaker_shift else 'no-shift')
    tags.append('dg' if args.use_dynamic_gate else 'no-dg')
    tags.append('ukd' if args.use_unidirectional_kd else 'no-ukd')
    tags.append('rkd' if args.use_reliability_kd else 'no-rkd')
    tags.append('cb' if args.use_class_balanced else 'no-cb')
    if getattr(args, 'label_smoothing', 0.0) > 0:
        tags.append('ls{}'.format(args.label_smoothing))
    if args.feature_dropout > 0:
        tags.append('fd{}'.format(args.feature_dropout))
    if args.modality_dropout > 0:
        tags.append('md{}'.format(args.modality_dropout))
    if args.audio_dropout >= 0:
        tags.append('ad{}'.format(args.audio_dropout))
    if args.video_dropout >= 0:
        tags.append('vd{}'.format(args.video_dropout))
    if args.feature_noise_std > 0:
        tags.append('noise{}'.format(args.feature_noise_std))
    tags.append('save-{}'.format(args.save_metric))
    tags.append('s{}'.format(args.seed))
    tags.append(datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    if args.run_name:
        tags.insert(0, sanitize_name(args.run_name))
    return sanitize_name('_'.join(tags))


def save_config(args):
    config_path = os.path.join(args.output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)


def get_metric(metrics, name):
    if name == 'none':
        return None
    if name not in metrics:
        raise ValueError('Unknown metric: {}'.format(name))
    return metrics[name]


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(dataset, num_classes, beta=0.999):
    counts = torch.zeros(num_classes)
    for vid in dataset.vids:
        for label in dataset.labels[vid]:
            counts[label] += 1
    effective_num = 1.0 - beta ** counts
    weights = (1.0 - beta) / effective_num.clamp_min(1e-8)
    weights = weights / weights.sum() * num_classes
    return weights


def reliability_aware_kd_loss(student_logits, teacher_logits, labels,
                              tau=2.0, num_classes=7, ce_loss_fn=None):
    with torch.no_grad():
        teacher_probs = torch.softmax(teacher_logits, dim=-1)
        ent = -(teacher_probs * torch.log(teacher_probs.clamp_min(1e-8))).sum(dim=-1)
        reliability = (1.0 - ent / math.log(num_classes)).clamp(0.0, 1.0)

    teacher_soft = torch.softmax(teacher_logits.detach() / tau, dim=-1)
    student_log_soft = F.log_softmax(student_logits / tau, dim=-1)
    per_sample_kd = F.kl_div(student_log_soft, teacher_soft,
                             reduction='none').sum(dim=-1) * (tau ** 2)
    weighted_kd = (reliability * per_sample_kd).sum() / reliability.sum().clamp_min(1e-6)

    if ce_loss_fn is None:
        ce_loss_fn = nn.CrossEntropyLoss()
    ce_val = ce_loss_fn(student_logits, labels)
    return ce_val + weighted_kd


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def cosine_similarity(a, b, eps=1e-8):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + eps)


def pearson_correlation(a, b, eps=1e-8):
    return cosine_similarity(a - a.mean(1).unsqueeze(1),
                             b - b.mean(1).unsqueeze(1), eps)


def inter_class_relation(y_s, y_t):
    return 1 - pearson_correlation(y_s, y_t).mean()


def intra_class_relation(y_s, y_t):
    return inter_class_relation(y_s.transpose(0, 1), y_t.transpose(0, 1))

class Logit_Loss(nn.Module):
    def __init__(self, beta=1.0, gamma=1.0, tau=2.0):
        super(Logit_Loss, self).__init__()
        self.beta = beta
        self.gamma = gamma
        self.tau = tau

    def forward(self, z_s, z_t):
        y_s = (z_s / self.tau).softmax(dim=1)
        y_t = (z_t / self.tau).softmax(dim=1)
        inter_loss = self.tau**2 * inter_class_relation(y_s, y_t)
        intra_loss = self.tau**2 * intra_class_relation(y_s, y_t)
        kd_loss = self.beta * inter_loss + self.gamma * intra_loss
        return kd_loss

class Feature_Loss(nn.Module):
    def __init__(self, temp=1.0):
        super(Feature_Loss, self).__init__()
        self.t = temp

    def forward(self, other_embd, text_embd):
        text_embd = F.normalize(text_embd, p=2, dim=1)
        other_embd = F.normalize(other_embd, p=2, dim=1)
        target = torch.matmul(text_embd, text_embd.transpose(0,1))
        x = torch.matmul(text_embd, other_embd.transpose(0,1))
        log_q = torch.log_softmax(x / self.t, dim=1)
        p = torch.softmax(target / self.t, dim=1)
        return F.kl_div(log_q, p, reduction='batchmean')

def CE_Loss(args, pred_outs, logit_t, hidden_s, hidden_t, labels):
    ori_loss = nn.CrossEntropyLoss()
    ori_loss = ori_loss(pred_outs, labels)
    logit_loss = Logit_Loss().cuda()
    logit_loss = logit_loss(pred_outs, logit_t)
    feature_loss = Feature_Loss().cuda()
    feature_loss = feature_loss(hidden_s, hidden_t)
    loss_val = ori_loss + 0.1*logit_loss + feature_loss
    return ori_loss + logit_loss


class MultiModalMemoryBank(object):
    def __init__(self, hidden_dim, size, device):
        self.size = size
        self.ptr = 0
        self.full = False
        self.banks = {
            'text': torch.zeros(size, hidden_dim, device=device),
            'audio': torch.zeros(size, hidden_dim, device=device),
            'video': torch.zeros(size, hidden_dim, device=device),
        }
        self.sample_ids = [None] * size
        self.labels = torch.full((size,), -1, dtype=torch.long, device=device)

    def __len__(self):
        return self.size if self.full else self.ptr

    def get(self, modality):
        current_size = len(self)
        if current_size == 0:
            return None, None, None
        return self.banks[modality][:current_size], self.sample_ids[:current_size], self.labels[:current_size]

    @torch.no_grad()
    def update(self, reps, sample_ids, labels):
        if self.size <= 0:
            return
        batch_size = reps['text'].size(0)
        if batch_size == 0:
            return

        if batch_size >= self.size:
            for modality in self.banks:
                self.banks[modality].copy_(F.normalize(reps[modality][-self.size:].detach(), dim=-1))
            self.sample_ids = list(sample_ids[-self.size:])
            self.labels.copy_(labels[-self.size:].detach())
            self.ptr = 0
            self.full = True
            return

        end = self.ptr + batch_size
        labels = labels.detach().long()
        for modality in self.banks:
            values = F.normalize(reps[modality].detach(), dim=-1)
            if end <= self.size:
                self.banks[modality][self.ptr:end] = values
            else:
                first = self.size - self.ptr
                self.banks[modality][self.ptr:] = values[:first]
                self.banks[modality][:end - self.size] = values[first:]

        if end <= self.size:
            self.sample_ids[self.ptr:end] = sample_ids
            self.labels[self.ptr:end] = labels
        else:
            first = self.size - self.ptr
            self.sample_ids[self.ptr:] = sample_ids[:first]
            self.sample_ids[:end - self.size] = sample_ids[first:]
            self.labels[self.ptr:] = labels[:first]
            self.labels[:end - self.size] = labels[first:]

        self.ptr = end % self.size
        self.full = self.full or end >= self.size


def contrastive_pair_loss(anchor, positive, temp, memory_positive=None, anchor_ids=None, memory_ids=None):
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    keys = positive
    if memory_positive is not None:
        keys = torch.cat([keys, memory_positive.detach()], dim=0)
    logits = torch.matmul(anchor, keys.transpose(0, 1)) / temp
    if memory_positive is not None and anchor_ids is not None and memory_ids is not None:
        duplicate_mask = torch.tensor(
            [[anchor_id == memory_id for memory_id in memory_ids] for anchor_id in anchor_ids],
            dtype=torch.bool,
            device=anchor.device,
        )
        logits[:, positive.size(0):] = logits[:, positive.size(0):].masked_fill(duplicate_mask, -1e9)
    targets = torch.arange(anchor.size(0), device=anchor.device)
    return F.cross_entropy(logits, targets)


def supervised_contrastive_pair_loss(anchor, positive, anchor_labels, temp, memory_positive=None, memory_labels=None):
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    keys = positive
    key_labels = anchor_labels
    if memory_positive is not None and memory_labels is not None:
        keys = torch.cat([keys, memory_positive.detach()], dim=0)
        key_labels = torch.cat([key_labels, memory_labels.detach()], dim=0)

    logits = torch.matmul(anchor, keys.transpose(0, 1)) / temp
    logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
    positive_mask = anchor_labels.unsqueeze(1).eq(key_labels.unsqueeze(0))
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if valid.sum() == 0:
        return torch.zeros((), device=anchor.device)

    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_weight = positive_mask.float() / positive_count.clamp_min(1).unsqueeze(1).float()
    return -(positive_weight[valid] * log_prob[valid]).sum(dim=1).mean()


def multimodal_contrastive_loss(hiddens, args, memory_bank=None, sample_ids=None, labels=None):
    pairs = [('text', 'audio'), ('text', 'video'), ('audio', 'video')]
    losses = []
    for left, right in pairs:
        right_memory, right_ids, right_labels = memory_bank.get(right) if memory_bank is not None else (None, None, None)
        left_memory, left_ids, left_labels = memory_bank.get(left) if memory_bank is not None else (None, None, None)
        if args.contrastive_mode == 'supervised':
            losses.append(supervised_contrastive_pair_loss(hiddens[left], hiddens[right], labels, args.contrastive_temp, right_memory, right_labels))
            losses.append(supervised_contrastive_pair_loss(hiddens[right], hiddens[left], labels, args.contrastive_temp, left_memory, left_labels))
        else:
            losses.append(contrastive_pair_loss(hiddens[left], hiddens[right], args.contrastive_temp, right_memory, sample_ids, right_ids))
            losses.append(contrastive_pair_loss(hiddens[right], hiddens[left], args.contrastive_temp, left_memory, sample_ids, left_ids))
    return torch.stack(losses).mean()


def mutual_distillation_loss(logits, hiddens, args):
    pairs = [('text', 'audio'), ('text', 'video'), ('audio', 'video')]
    logit_criterion = Logit_Loss(tau=args.kd_tau).cuda()
    feature_criterion = Feature_Loss(temp=args.feature_kd_temp).cuda()
    logit_losses, feature_losses = [], []

    for left, right in pairs:
        logit_losses.append(logit_criterion(logits[left], logits[right].detach()))
        logit_losses.append(logit_criterion(logits[right], logits[left].detach()))
        feature_losses.append(feature_criterion(hiddens[left], hiddens[right].detach()))
        feature_losses.append(feature_criterion(hiddens[right], hiddens[left].detach()))

    return torch.stack(logit_losses).mean(), torch.stack(feature_losses).mean()


def entropy_weight(logits):
    probs = torch.softmax(logits, dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
    max_entropy = math.log(logits.size(-1))
    return (1.0 - entropy / max_entropy).clamp(0.0, 1.0)


def reliability_guided_decoupled_kd_loss(model, logits, hiddens, umask_bool, args):
    if model.last_decoupled is None:
        zero = torch.zeros((), device=umask_bool.device)
        return zero, zero, zero

    shared = {name: value[umask_bool] for name, value in model.last_decoupled['shared'].items()}
    private = {name: value[umask_bool] for name, value in model.last_decoupled['private'].items()}
    recon = {name: value[umask_bool] for name, value in model.last_decoupled['recon'].items()}

    with torch.no_grad():
        text_probs = torch.softmax(logits['text'], dim=-1)
        reliabilities = {}
        text_rel = entropy_weight(logits['text']) * args.text_reliability_prior
        reliabilities['text'] = text_rel
        for modality in ('audio', 'video'):
            probs = torch.softmax(logits[modality], dim=-1)
            agreement = (probs * text_probs).sum(dim=-1)
            reliabilities[modality] = entropy_weight(logits[modality]) * agreement

    logit_losses = []
    feature_losses = []
    modality_student_weights = {
        'text': args.decoupled_text_student_weight,
        'audio': args.decoupled_audio_student_weight,
        'video': args.decoupled_video_student_weight,
    }
    modalities = ('text', 'audio', 'video')
    for student in modalities:
        student_weight = modality_student_weights[student]
        if student_weight <= 0:
            continue
        teachers = [name for name in modalities if name != student]
        teacher_weights = torch.stack([reliabilities[name] for name in teachers], dim=1)
        teacher_weights = teacher_weights / teacher_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        with torch.no_grad():
            teacher_probs = torch.zeros_like(torch.softmax(logits[student], dim=-1))
            teacher_shared = torch.zeros_like(shared[student])
            for idx, teacher in enumerate(teachers):
                weight = teacher_weights[:, idx].unsqueeze(-1)
                teacher_probs = teacher_probs + weight * torch.softmax(logits[teacher] / args.kd_tau, dim=-1)
                teacher_shared = teacher_shared + weight * F.normalize(shared[teacher], dim=-1)

        student_log_probs = F.log_softmax(logits[student] / args.kd_tau, dim=-1)
        logit_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * (args.kd_tau ** 2)
        feature_loss = F.mse_loss(F.normalize(shared[student], dim=-1), teacher_shared)
        logit_losses.append(student_weight * logit_loss)
        feature_losses.append(student_weight * feature_loss)

    if logit_losses:
        distill_loss = args.decoupled_logit_kd_weight * torch.stack(logit_losses).mean()
        distill_loss = distill_loss + args.decoupled_feature_kd_weight * torch.stack(feature_losses).mean()
    else:
        distill_loss = torch.zeros((), device=umask_bool.device)

    recon_losses = []
    orth_losses = []
    for modality in modalities:
        recon_losses.append(F.mse_loss(recon[modality], hiddens[modality].detach()))
        shared_norm = F.normalize(shared[modality], dim=-1)
        private_norm = F.normalize(private[modality], dim=-1)
        orth_losses.append((shared_norm * private_norm).sum(dim=-1).pow(2).mean())
    recon_loss = torch.stack(recon_losses).mean()
    orth_loss = torch.stack(orth_losses).mean()
    total = distill_loss + args.decoupled_recon_weight * recon_loss + args.decoupled_orth_weight * orth_loss
    return total, recon_loss, orth_loss


def build_shift_targets(qmask, labels, umask):
    batch_size, seq_len = labels.size()
    shift_targets = torch.zeros(batch_size, seq_len, dtype=torch.long, device=labels.device)
    shift_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=labels.device)
    speaker_ids = qmask.long()
    valid_mask = umask.bool()
    for batch_idx in range(batch_size):
        last_by_speaker = {}
        for utt_idx in range(seq_len):
            if not valid_mask[batch_idx, utt_idx]:
                continue
            speaker_id = int(speaker_ids[batch_idx, utt_idx].item())
            if speaker_id in last_by_speaker:
                prev_idx = last_by_speaker[speaker_id]
                shift_targets[batch_idx, utt_idx] = int(labels[batch_idx, utt_idx].item() != labels[batch_idx, prev_idx].item())
                shift_mask[batch_idx, utt_idx] = True
            last_by_speaker[speaker_id] = utt_idx
    return shift_targets, shift_mask


def apply_feature_regularization(args, text, audio, video, train):
    if not train:
        return text, audio, video

    if args.feature_noise_std > 0:
        text = text + torch.randn_like(text) * args.feature_noise_std
        audio = audio + torch.randn_like(audio) * args.feature_noise_std
        video = video + torch.randn_like(video) * args.feature_noise_std

    if args.feature_dropout > 0:
        text = F.dropout(text, p=args.feature_dropout, training=True)
        audio = F.dropout(audio, p=args.feature_dropout, training=True)
        video = F.dropout(video, p=args.feature_dropout, training=True)

    audio_dropout = args.modality_dropout if args.audio_dropout < 0 else args.audio_dropout
    video_dropout = args.modality_dropout if args.video_dropout < 0 else args.video_dropout

    if audio_dropout > 0:
        keep_prob = 1.0 - audio_dropout
        audio_mask = (torch.rand(audio.size(0), audio.size(1), 1, device=audio.device) < keep_prob).float()
        audio = audio * audio_mask / keep_prob

    if video_dropout > 0:
        keep_prob = 1.0 - video_dropout
        video_mask = (torch.rand(video.size(0), video.size(1), 1, device=video.device) < keep_prob).float()
        video = video * video_mask / keep_prob

    return text, audio, video


def train_or_eval_model(args, model, data_loader, epoch, optimizer=None, scheduler=None, train=False, memory_bank=None, class_weights=None):
    losses, preds, labels, masks = [], [], [], []
    losses_a_kd, losses_v_kd, losses_mutual_kd, losses_cl = [], [], [], []
    losses_decoupled_kd, losses_shift = [], []
    losses_decoupled_recon, losses_decoupled_orth = [], []

    assert not train or optimizer!=None
    model.cuda()
    ls = getattr(args, 'label_smoothing', 0.0)
    if class_weights is not None:
        ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=ls)
    else:
        ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)
    shift_loss_fn = nn.CrossEntropyLoss()
    if train:
        model.train()
    else:
        model.eval()

    for data in data_loader:
        if train:
            optimizer.zero_grad()
        vids = data[-1]
        text, audio, video, audio_kd, video_kd, qmask, umask, label = [d.cuda() for d in data[:-1]]
        lengths = [(umask[j] == 1).nonzero().tolist()[-1][0] + 1 for j in range(len(umask))]
        sample_ids = []
        for batch_idx, vid in enumerate(vids):
            sample_ids.extend([str(vid) + '_' + str(utt_idx) for utt_idx in range(lengths[batch_idx])])

        # t_logit, a_logit, v_logit, t_hidden, a_hidden, v_hidden = model(text, audio, video, umask, qmask, lengths)
        text, audio_kd, video_kd = apply_feature_regularization(args, text, audio_kd, video_kd, train)
        t_logit, a_logit, v_logit, t_hidden, a_hidden, v_hidden = model(text, audio_kd, video_kd, umask, qmask, lengths)
        # t_log_probs = model(text, audio_kd, video_kd, umask, qmask, lengths)


        umask_bool = umask.bool()
        labels_ = label[umask_bool]

        logit_t = t_logit[umask_bool]
        logit_a = a_logit[umask_bool]
        logit_v = v_logit[umask_bool]

        hidden_t = t_hidden[umask_bool]
        hidden_a = a_hidden[umask_bool]
        hidden_v = v_hidden[umask_bool]

        loss_kd_a = CE_Loss(args, logit_a, logit_t, hidden_a, hidden_t, labels_)
        loss_kd_v = CE_Loss(args, logit_v, logit_t, hidden_v, hidden_t, labels_)
        if args.use_reliability_kd:
            with torch.no_grad():
                t_probs = torch.softmax(logit_t, dim=-1)
                t_ent = -(t_probs * torch.log(t_probs.clamp_min(1e-8))).sum(dim=-1)
                kd_scale = (1.0 - t_ent / math.log(args.clsNum)).clamp(0.0, 1.0).mean()
            loss_kd_a = loss_kd_a * kd_scale
            loss_kd_v = loss_kd_v * kd_scale

        loss_main = ce_loss_fn(logit_t, labels_)
        loss_val = loss_main
        if args.use_unidirectional_kd:
            loss_val = loss_val + args.audio_kd_weight * loss_kd_a + args.video_kd_weight * loss_kd_v

        mutual_kd_value = torch.zeros((), device=labels_.device)
        if args.use_mutual_kd:
            logits = {'text': logit_t, 'audio': logit_a, 'video': logit_v}
            hiddens = {'text': hidden_t, 'audio': hidden_a, 'video': hidden_v}
            mutual_logit_loss, mutual_feature_loss = mutual_distillation_loss(logits, hiddens, args)
            mutual_kd_value = args.mutual_logit_kd_weight * mutual_logit_loss + args.mutual_feature_kd_weight * mutual_feature_loss
            if args.aux_unimodal_ce_weight > 0:
                mutual_kd_value = mutual_kd_value + args.aux_unimodal_ce_weight * (ce_loss_fn(logit_a, labels_) + ce_loss_fn(logit_v, labels_)) / 2
            loss_val = loss_val + mutual_kd_value

        contrastive_value = torch.zeros((), device=labels_.device)
        if args.use_contrastive:
            hiddens = {'text': hidden_t, 'audio': hidden_a, 'video': hidden_v}
            contrastive_value = multimodal_contrastive_loss(hiddens, args, memory_bank if train and args.use_memory_bank else None, sample_ids, labels_)
            loss_val = loss_val + args.contrastive_weight * contrastive_value

        decoupled_kd_value = torch.zeros((), device=labels_.device)
        decoupled_recon_value = torch.zeros((), device=labels_.device)
        decoupled_orth_value = torch.zeros((), device=labels_.device)
        if args.use_decoupled_kd:
            logits = {'text': logit_t, 'audio': logit_a, 'video': logit_v}
            hiddens = {'text': hidden_t, 'audio': hidden_a, 'video': hidden_v}
            decoupled_kd_value, decoupled_recon_value, decoupled_orth_value = reliability_guided_decoupled_kd_loss(model, logits, hiddens, umask_bool, args)
            loss_val = loss_val + decoupled_kd_value

        shift_value = torch.zeros((), device=labels_.device)
        if args.use_speaker_shift and model.last_shift_logits is not None:
            shift_targets, shift_mask = build_shift_targets(qmask, label, umask)
            if shift_mask.sum() > 0:
                shift_value = shift_loss_fn(model.last_shift_logits[shift_mask], shift_targets[shift_mask])
                loss_val = loss_val + args.speaker_shift_weight * shift_value


        pred_ = torch.argmax(logit_t , dim=1)
        preds.append(pred_.data.cpu().numpy())
        labels.append(labels_.data.cpu().numpy())
        masks.append(umask.view(-1).cpu().numpy())

        losses.append(loss_val.item())
        losses_a_kd.append(loss_kd_a.item())
        losses_v_kd.append(loss_kd_v.item())
        losses_mutual_kd.append(mutual_kd_value.item())
        losses_cl.append(contrastive_value.item())
        losses_decoupled_kd.append(decoupled_kd_value.item())
        losses_shift.append(shift_value.item())
        losses_decoupled_recon.append(decoupled_recon_value.item())
        losses_decoupled_orth.append(decoupled_orth_value.item())
        if train:
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            optimizer.step()
            scheduler.step()
            if args.use_contrastive and args.use_memory_bank and memory_bank is not None:
                memory_bank.update({'text': hidden_t, 'audio': hidden_a, 'video': hidden_v}, sample_ids, labels_)
    if preds!=[]:
        preds = np.concatenate(preds)
        masks = np.concatenate(masks)
        labels = np.concatenate(labels)
    else:
        return (float('nan'), float('nan'), [], [], [], float('nan'), float('nan'), float('nan'),
                float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan'))

    avg_loss = round(np.sum(losses) / len(losses), 4)
    avg_loss_a_kd = round(np.sum(losses_a_kd) / len(losses_a_kd), 4)
    avg_loss_v_kd = round(np.sum(losses_v_kd) / len(losses_v_kd), 4)
    avg_loss_mutual_kd = round(np.sum(losses_mutual_kd) / len(losses_mutual_kd), 4)
    avg_loss_cl = round(np.sum(losses_cl) / len(losses_cl), 4)
    avg_loss_decoupled_kd = round(np.sum(losses_decoupled_kd) / len(losses_decoupled_kd), 4)
    avg_loss_shift = round(np.sum(losses_shift) / len(losses_shift), 4)
    avg_loss_decoupled_recon = round(np.sum(losses_decoupled_recon) / len(losses_decoupled_recon), 4)
    avg_loss_decoupled_orth = round(np.sum(losses_decoupled_orth) / len(losses_decoupled_orth), 4)
    avg_accuracy = round(accuracy_score(labels, preds) * 100, 2)
    avg_fscore = round(f1_score(labels, preds, average='weighted') * 100, 2)
    return avg_loss, avg_accuracy, labels, preds, masks, avg_fscore, avg_loss_a_kd, avg_loss_v_kd, avg_loss_mutual_kd, avg_loss_cl, avg_loss_decoupled_kd, avg_loss_shift, avg_loss_decoupled_recon, avg_loss_decoupled_orth


def _SaveModel(model, save_path, model_name):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), os.path.join(save_path, model_name))


def save_labels_and_preds(labels, preds, filename, metadata=None):
    data = {
        'labels': labels.tolist(),
        'preds': preds.tolist()
    }
    if metadata is not None:
        data['metadata'] = metadata
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

def model_train(model, optimizer, scheduler, train_loader, dev_loader, test_loader, args):
    best_score, best_loss, best_label, best_pred, best_mask = None, None, None, None, None
    best_stop_score, bad_epochs = None, 0
    history = []
    memory_bank = None
    if args.use_contrastive and args.use_memory_bank:
        memory_bank = MultiModalMemoryBank(args.hidden_dim, args.memory_bank_size, torch.device('cuda'))

    class_weights = None
    if args.use_class_balanced:
        class_weights = compute_class_weights(train_loader.dataset, args.clsNum, args.cb_beta).cuda()
        print('class_weights: {}'.format([round(w, 4) for w in class_weights.tolist()]))

    for epoch in range(args.epochs):
        start = time.time()
        train_loss, train_acc, _, _, _, train_fscore, train_loss_a_kd, train_loss_v_kd, train_loss_mutual_kd, train_loss_cl, train_loss_decoupled_kd, train_loss_shift, train_loss_decoupled_recon, train_loss_decoupled_orth = train_or_eval_model(args, model, train_loader, epoch, optimizer, scheduler, True, memory_bank, class_weights)
        valid_loss, valid_acc, _, _, _, valid_fscore, valid_loss_a_kd, valid_loss_v_kd, valid_loss_mutual_kd, valid_loss_cl, valid_loss_decoupled_kd, valid_loss_shift, valid_loss_decoupled_recon, valid_loss_decoupled_orth = train_or_eval_model(args, model, dev_loader, epoch, class_weights=class_weights)
        test_loss, test_acc, label, pred, _, test_fscore, test_loss_a_kd, test_loss_v_kd, test_loss_mutual_kd, test_loss_cl, test_loss_decoupled_kd, test_loss_shift, test_loss_decoupled_recon, test_loss_decoupled_orth = train_or_eval_model(args, model, test_loader, epoch, class_weights=class_weights)
        elapsed = round(time.time() - start, 2)
        epoch_metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'train_fscore': train_fscore,
            'valid_loss': valid_loss,
            'valid_acc': valid_acc,
            'valid_fscore': valid_fscore,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'test_fscore': test_fscore,
            'train_loss_a_kd': train_loss_a_kd,
            'train_loss_v_kd': train_loss_v_kd,
            'train_loss_mutual_kd': train_loss_mutual_kd,
            'train_loss_cl': train_loss_cl,
            'valid_loss_a_kd': valid_loss_a_kd,
            'valid_loss_v_kd': valid_loss_v_kd,
            'valid_loss_mutual_kd': valid_loss_mutual_kd,
            'valid_loss_cl': valid_loss_cl,
            'test_loss_a_kd': test_loss_a_kd,
            'test_loss_v_kd': test_loss_v_kd,
            'test_loss_mutual_kd': test_loss_mutual_kd,
            'test_loss_cl': test_loss_cl,
            'train_loss_decoupled_kd': train_loss_decoupled_kd,
            'train_loss_shift': train_loss_shift,
            'train_loss_decoupled_recon': train_loss_decoupled_recon,
            'train_loss_decoupled_orth': train_loss_decoupled_orth,
            'valid_loss_decoupled_kd': valid_loss_decoupled_kd,
            'valid_loss_shift': valid_loss_shift,
            'valid_loss_decoupled_recon': valid_loss_decoupled_recon,
            'valid_loss_decoupled_orth': valid_loss_decoupled_orth,
            'test_loss_decoupled_kd': test_loss_decoupled_kd,
            'test_loss_shift': test_loss_shift,
            'test_loss_decoupled_recon': test_loss_decoupled_recon,
            'test_loss_decoupled_orth': test_loss_decoupled_orth,
            'elapsed': elapsed,
        }
        history.append(epoch_metrics)
        with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=4)

        print(f'epoch: {epoch}, train_loss: {train_loss}, train_acc: {train_acc}, train_fscore: {train_fscore} valid_loss: {valid_loss}, valid_acc: {valid_acc}, valid_fscore: {valid_fscore},test_loss: {test_loss}, test_acc: {test_acc}, test_fscore: {test_fscore}, elapsed: {elapsed}')
        print(f'epoch: {epoch}, train_loss_a_kd: {train_loss_a_kd}, train_loss_v_kd: {train_loss_v_kd}, valid_loss_a_kd: {valid_loss_a_kd}, valid_loss_v_kd: {valid_loss_v_kd}, test_loss_a_kd: {test_loss_a_kd}, test_loss_v_kd: {test_loss_v_kd}')
        print(f'epoch: {epoch}, train_loss_mutual_kd: {train_loss_mutual_kd}, train_loss_cl: {train_loss_cl}, valid_loss_mutual_kd: {valid_loss_mutual_kd}, valid_loss_cl: {valid_loss_cl}, test_loss_mutual_kd: {test_loss_mutual_kd}, test_loss_cl: {test_loss_cl}')
        print(f'epoch: {epoch}, train_loss_decoupled_kd: {train_loss_decoupled_kd}, train_loss_shift: {train_loss_shift}, valid_loss_decoupled_kd: {valid_loss_decoupled_kd}, valid_loss_shift: {valid_loss_shift}, test_loss_decoupled_kd: {test_loss_decoupled_kd}, test_loss_shift: {test_loss_shift}')

        save_score = get_metric(epoch_metrics, args.save_metric)
        if best_score == None or save_score > best_score + args.min_delta:
            best_score = save_score
            _SaveModel(model, args.output_dir, 'best.bin')
            metadata = {
                'save_metric': args.save_metric,
                'best_score': best_score,
                'epoch_metrics': epoch_metrics,
                'config': vars(args),
            }
            save_labels_and_preds(label, pred, os.path.join(args.output_dir, 'best.json'), metadata)
            print(f'saved best checkpoint by {args.save_metric}={save_score} to {args.output_dir}')

        stop_score = get_metric(epoch_metrics, args.early_stop_metric)
        if stop_score is not None and args.patience > 0:
            if best_stop_score is None or stop_score > best_stop_score + args.min_delta:
                best_stop_score = stop_score
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f'early stopping at epoch {epoch} by {args.early_stop_metric}; best={best_stop_score}')
                    break



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate for training.')
    parser.add_argument('--l2', type=float, default=1e-6, help='l2 regularization weight.')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size for training.')
    parser.add_argument('--seed', type=int, default=2024, help='random seed for training.')
    parser.add_argument('--epochs', type=int, default=30, help='epoch for training.')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate.')
    parser.add_argument('--hidden_dim', type=int, default=768, help='hidden dimension.')
    parser.add_argument('--n_head', type=int, default=8, help='number of heads.')
    parser.add_argument('--temp', type=float, default=2.0, help='temperature for contrastive learning.')
    parser.add_argument('--clsNum', type=int, default=7, help='number of classes.')
    parser.add_argument('--train', type=str2bool, default=True, help='whether to train the model.')
    parser.add_argument('--use_contrastive', type=str2bool, default=False, help='enable utterance-level cross-modal contrastive learning.')
    parser.add_argument('--contrastive_mode', type=str, default='supervised', choices=['supervised', 'instance'], help='supervised uses emotion labels to avoid same-class false negatives; instance uses only same-utterance positives.')
    parser.add_argument('--contrastive_weight', type=float, default=0.05, help='weight for cross-modal contrastive loss.')
    parser.add_argument('--contrastive_temp', type=float, default=0.2, help='temperature for cross-modal InfoNCE.')
    parser.add_argument('--use_memory_bank', type=str2bool, default=False, help='enable memory bank negatives for contrastive learning.')
    parser.add_argument('--memory_bank_size', type=int, default=2048, help='number of historical utterance representations stored per modality.')
    parser.add_argument('--use_mutual_kd', type=str2bool, default=False, help='enable bidirectional multimodal mutual distillation.')
    parser.add_argument('--mutual_logit_kd_weight', type=float, default=0.02, help='weight for pairwise bidirectional logit distillation.')
    parser.add_argument('--mutual_feature_kd_weight', type=float, default=0.05, help='weight for pairwise bidirectional feature distillation.')
    parser.add_argument('--use_decoupled_kd', type=str2bool, default=False, help='enable reliability-guided decoupled cross-modal distillation.')
    parser.add_argument('--decoupled_logit_kd_weight', type=float, default=0.02, help='weight for reliability-guided logit distillation in decoupled KD.')
    parser.add_argument('--decoupled_feature_kd_weight', type=float, default=0.05, help='weight for shared-space feature distillation in decoupled KD.')
    parser.add_argument('--decoupled_recon_weight', type=float, default=0.02, help='weight for reconstructing original modality features from shared/private factors.')
    parser.add_argument('--decoupled_orth_weight', type=float, default=0.01, help='weight for shared/private orthogonality regularization.')
    parser.add_argument('--decoupled_text_student_weight', type=float, default=0.0, help='student weight for text in decoupled KD; default avoids weak-to-text negative transfer.')
    parser.add_argument('--decoupled_audio_student_weight', type=float, default=1.0, help='student weight for audio in decoupled KD.')
    parser.add_argument('--decoupled_video_student_weight', type=float, default=1.0, help='student weight for video in decoupled KD.')
    parser.add_argument('--text_reliability_prior', type=float, default=1.2, help='prior multiplier for text reliability in decoupled KD.')
    parser.add_argument('--kd_tau', type=float, default=2.0, help='temperature for logit distillation.')
    parser.add_argument('--feature_kd_temp', type=float, default=1.0, help='temperature for feature relation distillation.')
    parser.add_argument('--aux_unimodal_ce_weight', type=float, default=0.1, help='auxiliary CE weight for audio/video branches during mutual KD.')
    parser.add_argument('--use_unidirectional_kd', type=str2bool, default=True, help='enable the original text-to-audio/video one-way KD auxiliary loss.')
    parser.add_argument('--audio_kd_weight', type=float, default=0.01, help='weight for original audio KD loss when use_unidirectional_kd is true.')
    parser.add_argument('--video_kd_weight', type=float, default=0.08, help='weight for original video KD loss when use_unidirectional_kd is true.')
    parser.add_argument('--use_reliability_kd', type=str2bool, default=False, help='weight one-way KD loss per sample by text teacher confidence (1 - normalized entropy).')
    parser.add_argument('--use_class_balanced', type=str2bool, default=False, help='use effective-number class-balanced CE loss for the main classifier.')
    parser.add_argument('--cb_beta', type=float, default=0.999, help='beta for effective-number class-balanced loss.')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='label smoothing for CrossEntropyLoss (0.0 = no smoothing).')
    parser.add_argument('--use_dynamic_gate', type=str2bool, default=False, help='enable dynamic modality gating in the fusion classifier.')
    parser.add_argument('--use_speaker_shift', type=str2bool, default=False, help='enable speaker-shift-aware context refinement and auxiliary shift prediction.')
    parser.add_argument('--speaker_shift_weight', type=float, default=0.1, help='auxiliary CE weight for same-speaker emotion shift prediction.')
    parser.add_argument('--feature_dropout', type=float, default=0.0, help='dropout applied to first-stage features during fusion training.')
    parser.add_argument('--modality_dropout', type=float, default=0.0, help='utterance-level dropout for audio/video features during fusion training.')
    parser.add_argument('--audio_dropout', type=float, default=-1.0, help='override modality_dropout for audio only; negative value uses modality_dropout.')
    parser.add_argument('--video_dropout', type=float, default=-1.0, help='override modality_dropout for video only; negative value uses modality_dropout.')
    parser.add_argument('--feature_noise_std', type=float, default=0.0, help='Gaussian noise std applied to first-stage features during fusion training.')
    parser.add_argument('--save_metric', type=str, default='test_acc', choices=['test_acc', 'test_fscore', 'valid_acc', 'valid_fscore'], help='metric used to save best.bin and best.json.')
    parser.add_argument('--early_stop_metric', type=str, default='none', choices=['none', 'test_acc', 'test_fscore', 'valid_acc', 'valid_fscore'], help='metric used for optional early stopping.')
    parser.add_argument('--patience', type=int, default=0, help='number of non-improving epochs before early stopping; 0 disables early stopping.')
    parser.add_argument('--min_delta', type=float, default=0.0, help='minimum metric improvement required for saving/early stopping.')
    parser.add_argument('--run_name', type=str, default='', help='optional human-readable experiment name used in the save directory.')
    args = parser.parse_args()
    if not 0 <= args.feature_dropout < 1:
        raise ValueError('--feature_dropout must be in [0, 1).')
    if not 0 <= args.modality_dropout < 1:
        raise ValueError('--modality_dropout must be in [0, 1).')
    if args.audio_dropout >= 1:
        raise ValueError('--audio_dropout must be negative or in [0, 1).')
    if args.video_dropout >= 1:
        raise ValueError('--video_dropout must be negative or in [0, 1).')
    if args.feature_noise_std < 0:
        raise ValueError('--feature_noise_std must be non-negative.')
    for name in ('decoupled_logit_kd_weight', 'decoupled_feature_kd_weight', 'decoupled_recon_weight',
                 'decoupled_orth_weight', 'decoupled_text_student_weight', 'decoupled_audio_student_weight',
                 'decoupled_video_student_weight', 'text_reliability_prior', 'speaker_shift_weight'):
        if getattr(args, name) < 0:
            raise ValueError('--{} must be non-negative.'.format(name))
    args.experiment_name = build_experiment_name(args)
    args.output_dir = os.path.join(BASE_DIR, 'save_model', 'runs', args.experiment_name)
    os.makedirs(args.output_dir, exist_ok=False)
    save_config(args)
    print('experiment_name: {}'.format(args.experiment_name))
    print('output_dir: {}'.format(args.output_dir))

    # set seed
    seed_everything(args.seed)

    # create dataloader
    train_path = os.path.join(BASE_DIR, 'feature', 'first_stage_train_features.pkl')
    dev_path = os.path.join(BASE_DIR, 'feature', 'first_stage_dev_features.pkl')
    test_path = os.path.join(BASE_DIR, 'feature', 'first_stage_test_features.pkl')

    train_dataset = MELD_MM_Dataset(train_path)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=16, collate_fn=train_dataset.collate_fn)

    dev_dataset = MELD_MM_Dataset(dev_path)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=16, collate_fn=dev_dataset.collate_fn)

    test_dataset = MELD_MM_Dataset(test_path)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=16, collate_fn=test_dataset.collate_fn)

    # create model
    model = Transformer_Based_Model(args)
    total_params = sum(p.numel() for p in model.parameters())
    print('total parameters: {}'.format(total_params))
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('training parameters: {}'.format(total_trainable_params))

    if not args.train:
        model.load_state_dict(torch.load(os.path.join(BASE_DIR, 'model', 'first_stage_model.pth')))

    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = len(train_loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.l2)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

    model_train(model, optimizer, scheduler, train_loader, dev_loader, test_loader, args)
