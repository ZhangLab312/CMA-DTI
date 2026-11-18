import copy
import time
from random import sample as SAMPLE
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, precision_recall_curve, auc, \
    average_precision_score, accuracy_score
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from dataset.getdataset import Mydataset, collatef
from utils.attention import FeedForward, SelfAttention



def get_nlayers(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class HybridAttention(nn.Module):
    def __init__(self, embeddings_dim=1024, output_dim=128, dropout=0.25, kernel_size=9, conv_dropout: float = 0.25):
        super(HybridAttention, self).__init__()
        
        self.feature_convolution = nn.Conv1d(embeddings_dim, embeddings_dim, kernel_size, stride=1,
                                             padding=kernel_size // 2)
        self.attention_convolution = nn.Conv1d(embeddings_dim, embeddings_dim, kernel_size, stride=1,
                                               padding=kernel_size // 2)
        
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(conv_dropout)

        self.linear = nn.Sequential(
            nn.Linear(2 * embeddings_dim, output_dim),
            nn.Dropout(dropout),
            nn.ReLU()
        )

    def forward(self, x, mask=None):

        if mask is None:
            with torch.no_grad():
                position_sums = torch.sum(torch.abs(x), dim=-1)
                mask = position_sums > 1e-8
                batch_has_valid = mask.any(dim=1)
                if not batch_has_valid.all():
                    invalid_batches = ~batch_has_valid
                    mask[invalid_batches] = True
        x = x.permute(0, 2, 1)

        feature_output = self.feature_convolution(x)
        feature_output = self.dropout(feature_output)
        attention = self.attention_convolution(x)
        attention = attention.masked_fill(mask[:, None, :] == False, -1e9)
        weighted_sum = torch.sum(feature_output * self.softmax(attention), dim=-1)
        max_pool, _ = torch.max(feature_output, dim=-1)
        combined = torch.cat([weighted_sum, max_pool], dim=-1)
        output = self.linear(combined)
        
        return output


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()

        assert hid_dim % n_heads == 0

        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.device = device

        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)

        self.fc_o = nn.Linear(hid_dim, hid_dim)

        self.dropout = nn.Dropout(dropout)

        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim])).to(device)

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape[0]

        Q = self.fc_q(query)
        K = self.fc_k(key)
        V = self.fc_v(value)

        Q = Q.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale

        # energy = [batch size, n heads, query len, key len]

        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)

        attention = torch.softmax(energy, dim=-1)
        # attention = [batch size, n heads, query len, key len]

        x = torch.matmul(self.dropout(attention), V)
        # x = [batch size, n heads, query len, head dim]

        x = x.permute(0, 2, 1, 3).contiguous()
        # x = [batch size, query len, n heads, head dim]

        x = x.view(batch_size, -1, self.hid_dim)
        # x = [batch size, query len, hid dim]

        x = self.fc_o(x)
        # x = [batch size, query len, hid dim]

        return x, attention


class EnhancedInteractionBlock(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        self.device = device

        self.compound_attention = MultiHeadCrossAttention(hid_dim, n_heads, dropout, device)
        self.protein_attention = MultiHeadCrossAttention(hid_dim, n_heads, dropout, device)
        self.joint_attention = MultiHeadCrossAttention(hid_dim, n_heads, dropout, device)

        self.ln1 = nn.LayerNorm(hid_dim)
        self.ln2 = nn.LayerNorm(hid_dim)
        self.ln3 = nn.LayerNorm(hid_dim)

        self.ff = FeedForward(hid_dim, hid_dim, glu=True, dropout=dropout)
        self.ln4 = nn.LayerNorm(hid_dim)

        self.dropout = nn.Dropout(dropout)

        self.fusion = nn.Linear(hid_dim * 3, hid_dim)

    def forward(self, compound, protein, compound_mask=None, protein_mask=None):
        compound_attn, _ = self.compound_attention(compound, protein, protein, protein_mask)
        compound_out = self.ln1(compound + self.dropout(compound_attn))

        protein_attn, _ = self.protein_attention(protein, compound, compound, compound_mask)
        protein_out = self.ln2(protein + self.dropout(protein_attn))

        batch_size, comp_len, hid_dim = compound.shape
        _, prot_len, _ = protein.shape

        compound_pooled = torch.mean(compound_out, dim=1, keepdim=True)  # [batch_size, 1, hid_dim]
        protein_pooled = torch.mean(protein_out, dim=1, keepdim=True)  # [batch_size, 1, hid_dim]

        joint_features = torch.cat([compound_pooled, protein_pooled], dim=1)  # [batch_size, 2, hid_dim]

        joint_attn, _ = self.joint_attention(joint_features, joint_features, joint_features)
        joint_out = self.ln3(joint_features + self.dropout(joint_attn))

        compound_enhanced = joint_out[:, 0:1, :].expand(-1, comp_len, -1)
        protein_enhanced = joint_out[:, 1:2, :].expand(-1, prot_len, -1)

        compound_enhanced = self.ln4(compound_enhanced + self.dropout(self.ff(compound_enhanced)))
        protein_enhanced = self.ln4(protein_enhanced + self.dropout(self.ff(protein_enhanced)))

        return compound_enhanced, protein_enhanced


class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        self.ln = nn.LayerNorm(hid_dim)
        self.sa = SelfAttention(hid_dim, n_heads, dropout, device)
        self.cross_attn = MultiHeadCrossAttention(hid_dim, n_heads, dropout, device)
        self.ff = FeedForward(hid_dim, hid_dim, glu=True, dropout=dropout)
        self.do = nn.Dropout(dropout)

    def forward(self, trg, src, trg_mask=None, src_mask=None):
        # self attention
        trg = self.ln(trg + self.do(self.sa(trg, trg, trg, trg_mask)))
        # cross attention
        cross_attn_output, _ = self.cross_attn(trg, src, src, src_mask)
        trg = self.ln(trg + self.do(cross_attn_output))
        # feed forward
        trg = self.ln(trg + self.do(self.ff(trg)))

        return trg


class HierarchyT(nn.Module):
    def __init__(self, protein_dim, hid_dim, atom_dim, n_heads, n_enlayers, n_delayers, dropout, device):
        super().__init__()
        self.input_dim = protein_dim
        self.hid_dim = hid_dim
        self.n_enlayers = n_enlayers
        self.n_heads = n_heads

        self.bn = nn.BatchNorm1d(atom_dim)
        self.n_delayers = n_delayers

        self.hybrid_attention = HybridAttention(embeddings_dim=hid_dim, output_dim=hid_dim, dropout=dropout)
        
        self.Decoder = nn.ModuleList(
            [DecoderLayer(hid_dim, n_heads, dropout, device) for i
             in
             range(n_delayers)])
        self.device = device

        self.enhanced_interaction = EnhancedInteractionBlock(hid_dim, n_heads, dropout, device)

        self.protein_attention = nn.Linear(hid_dim, hid_dim)
        self.compound_attention = nn.Linear(hid_dim, hid_dim)
        self.inter_attention = nn.Linear(hid_dim, hid_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.leaky_relu = nn.LeakyReLU()
        self.fc = nn.Linear(self.input_dim, self.hid_dim)
        self.ft = nn.Linear(atom_dim, hid_dim)
        self.fc1 = nn.Linear(hid_dim * 2, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, 2)
        self.protmaxpool = nn.AdaptiveMaxPool1d(1)
        self.drugmaxpool = nn.AdaptiveMaxPool1d(1)

    def forward(self, protein, trg, trg_mask=None, src_mask=None):
        src = self.fc(protein)
        trg = self.ft(trg)

        if src_mask is None:

            src_mask = torch.ones(src.shape[0], src.shape[1], dtype=torch.bool, device=src.device)

        src_processed = self.hybrid_attention(src, src_mask)

        batch_size, seq_len, hid_dim = src.shape
        src_global = src_processed.unsqueeze(1).expand(-1, seq_len, -1)
        
        src = src + src_global

        for i in range(self.n_delayers):
            trg = self.Decoder[i](trg, src, trg_mask, src_mask)

        trg_enhanced, src_enhanced = self.enhanced_interaction(trg, src, trg_mask, src_mask)

        trg = trg_enhanced
        src = src_enhanced

        src_att = self.protein_attention(src)
        trg_att = self.compound_attention(trg)
        c_att = torch.unsqueeze(trg_att, 2).repeat(1, 1, src.shape[1], 1)
        p_att = torch.unsqueeze(src_att, 1).repeat(1, trg.shape[1], 1, 1)
        Attention_matrix = self.inter_attention(self.relu(c_att + p_att))
        Compound_attetion = torch.mean(Attention_matrix, 2)
        Protein_attetion = torch.mean(Attention_matrix, 1)
        Compound_attetion = self.sigmoid(Compound_attetion.permute(0, 2, 1))
        Protein_attetion = self.sigmoid(Protein_attetion.permute(0, 2, 1))
        CompoundConv = trg.permute(0, 2, 1) * 0.5 + trg.permute(0, 2, 1) * Compound_attetion
        ProteinConv = src.permute(0, 2, 1) * 0.5 + src.permute(0, 2, 1) * Protein_attetion
        CompoundConv = self.drugmaxpool(CompoundConv).squeeze(2)
        ProteinConv = self.protmaxpool(ProteinConv).squeeze(2)
        pair = torch.cat([CompoundConv, ProteinConv], dim=1)
        Pair = self.dropout1(pair)
        fully1 = self.leaky_relu(self.fc1(Pair))
        fully1 = self.dropout2(fully1)
        fully2 = self.leaky_relu(self.fc2(fully1))
        label = self.out(fully2)

        return label


class Classifier(nn.Module):
    def __init__(self, protein_dim, atom_dim, hid_dim, dropout):
        super().__init__()
        self.protein_dim = protein_dim
        self.atom_dim = atom_dim
        self.hid_dim = hid_dim
        self.protein_attention = nn.Linear(hid_dim, hid_dim)
        self.compound_attention = nn.Linear(hid_dim, hid_dim)
        self.inter_attention = nn.Linear(hid_dim, hid_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.leaky_relu = nn.LeakyReLU()
        self.fp = nn.Linear(self.protein_dim, self.hid_dim)
        self.fc = nn.Linear(self.atom_dim, self.hid_dim)
        self.fc1 = nn.Linear(hid_dim * 2, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.protmaxpool = nn.AdaptiveMaxPool1d(1)
        self.drugmaxpool = nn.AdaptiveMaxPool1d(1)
        self.out = nn.Linear(512, 2)

    def forward(self, compound, protein):
        compound = compound.reshape(-1, 32).unsqueeze(dim=0)
        protein = protein.unsqueeze(dim=0)
        trg = self.fc(compound)
        src = self.fp(protein)
        src_att = self.protein_attention(src)
        trg_att = self.compound_attention(trg)
        c_att = torch.unsqueeze(trg_att, 2).repeat(1, 1, src.shape[1], 1)
        p_att = torch.unsqueeze(src_att, 1).repeat(1, trg.shape[1], 1, 1)
        Attention_matrix = self.inter_attention(self.relu(c_att + p_att))
        Compound_attetion = torch.mean(Attention_matrix, 2)
        Protein_attetion = torch.mean(Attention_matrix, 1)
        Compound_attetion = self.sigmoid(Compound_attetion.permute(0, 2, 1))
        Protein_attetion = self.sigmoid(Protein_attetion.permute(0, 2, 1))
        CompoundConv = trg.permute(0, 2, 1) * 0.5 + trg.permute(0, 2, 1) * Compound_attetion
        ProteinConv = src.permute(0, 2, 1) * 0.5 + src.permute(
            0, 2, 1) * Protein_attetion
        CompoundConv = self.drugmaxpool(CompoundConv).squeeze(2)
        ProteinConv = self.protmaxpool(ProteinConv).squeeze(2)
        pair = torch.cat([CompoundConv, ProteinConv], dim=1)
        pair = self.dropout1(pair)
        fully1 = self.leaky_relu(self.fc1(pair))
        fully1 = self.dropout2(fully1)
        fully2 = self.leaky_relu(self.fc2(fully1))
        label = self.out(fully2)
        return label


class Predictor(nn.Module):
    def __init__(self, endecoder, classifier, device, atom_dim=32):
        super().__init__()

        self.endecoder = endecoder
        self.device = device
        self.classifier = classifier
        self.weight = nn.Parameter(torch.FloatTensor(atom_dim, atom_dim))
        nn.init.xavier_uniform_(self.weight)

    def init_weight(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def classify(self, compound, protein):
        compound = compound.reshape(1, -1)
        out = self.classifier(compound, protein)
        return out

    def forward(self, compound, protein):
        compound = compound.reshape(-1, 32)
        compound = torch.unsqueeze(compound, dim=0)
        protein = torch.unsqueeze(protein, dim=0)
        out = self.endecoder(protein, compound)
        return out

    def __call__(self, compound, protein, correct_interaction, train=True):

        Loss = nn.CrossEntropyLoss()

        if train:
            predicted_interaction = self.forward(compound, protein)
            classifier_pred_interation = self.classifier(compound, protein)
            loss = Loss(predicted_interaction, correct_interaction)
            loss_classifier = Loss(classifier_pred_interation, correct_interaction)
            return predicted_interaction, loss, classifier_pred_interation, loss_classifier

        else:
            predicted_interaction = self.forward(compound, protein)
            classifier_pred_interation = self.classifier(compound, protein)
            correct_labels = correct_interaction.to('cpu').data.numpy().item()
            ys = F.softmax(predicted_interaction, 1).to('cpu').data.numpy()
            cls_ys = F.softmax(classifier_pred_interation, 1).to('cpu').data.numpy()
            predicted_labels = np.argmax(ys)
            predicted_scores = ys[0, 1]
            cls_pred_labels = np.argmax(cls_ys)
            cls_pred_scores = cls_ys[0, 1]
            return correct_labels, predicted_labels, predicted_scores, cls_pred_labels, cls_pred_scores


class Trainer(object):
    def __init__(self, model, lr, weight_decay, batch):
        self.model = model
        self.optimizer = optim.Adam(self.model.parameters(),
                                    lr=float(lr), weight_decay=weight_decay)
        self.batch = batch

    def train(self, tranloader, device):
        batch = len(tranloader)
        self.model.train()
        loss_total = 0
        loss_cls_total = 0
        i = 0
        for item in tqdm(tranloader):
            for data in item:
                compounds, protein, interaction, sample = data
                compounds = compounds.to(device)
                protein = protein.to(device)
                interaction = interaction.to(device)
                y_pred, loss, cls_y_pred, loss_cls = self.model(compounds, protein, interaction)
                loss.backward()
                loss_cls.backward()
                loss_cls_total += loss_cls.item()
                loss_total += loss.item()
            self.optimizer.step()
            self.optimizer.zero_grad()



        return loss_total, loss_cls_total


class Tester(object):
    def __init__(self, model):
        self.model = model

    def test(self, testloader, device):
        self.model.eval()
        T, Y, S, Y_cls, S_cls = [], [], [], [], []
        for item in tqdm(testloader):
            for data in item:
                compounds, protein, interaction, sample = data
                compounds = compounds.to(device)
                protein = protein.to(device)
                interaction = interaction.to(device)
                correct_labels, predicted_labels, predicted_scores, cls_pred_labels, cls_pred_scores = self.model(
                    compounds, protein, interaction, train=False)
                T.append(correct_labels)
                Y.append(predicted_labels)
                S.append(predicted_scores)
                Y_cls.append(cls_pred_labels)
                S_cls.append(cls_pred_scores)
        AUC = roc_auc_score(T, S)
        AUC_cls = roc_auc_score(T, S_cls)
        tpr, fpr, _ = precision_recall_curve(T, S)
        PRAUC = auc(fpr, tpr)
        AUPRC = average_precision_score(T, S)
        precision = precision_score(T, Y)
        recall = recall_score(T, Y)
        acc = accuracy_score(T, Y)
        return AUC, AUC_cls, PRAUC, AUPRC, precision, recall, acc

    def save_AUCs(self, AUCs, filename):
        with open(filename, 'a') as f:
            f.write('\t'.join(map(str, AUCs)) + '\n')

    def save_model(self, model, filename):
        torch.save(model.state_dict(), filename)