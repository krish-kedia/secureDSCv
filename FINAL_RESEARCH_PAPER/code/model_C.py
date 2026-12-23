"""
SecureDSC Ablation Architecture (Model C)
=========================================
Ablation Baseline: Random pre-shared keys + Adaptive lambda scheduler
Removes CSI-based dynamic key generation, keeps adaptive lambda.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────
# TRANSFORMER UTILITIES
# ─────────────────────────────────────────────────────────────────
def generate_square_subsequent_mask(sz: int, device: torch.device):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# ─────────────────────────────────────────────────────────────────
# ADAPTIVE LAMBDA SCHEDULER (Enhancement 2)
# ─────────────────────────────────────────────────────────────────
class AdaptiveLambdaScheduler:
    def __init__(self, lambda_init: float = 8.0,
                 target_gap:   float = 1.5,
                 step_size:    float = 0.1,
                 lambda_min:   float = 1.0,
                 lambda_max:   float = 8.0):
        self.lam        = lambda_init
        self.target_gap = target_gap
        self.eta        = step_size
        self.lam_min    = lambda_min
        self.lam_max    = lambda_max
        self.history    = []

    def step(self, loss_bob: float, loss_eve: float):
        gap        = loss_eve - loss_bob
        direction  = 1 if gap < self.target_gap else -1
        self.lam   = float(max(self.lam_min, min(self.lam_max, self.lam + self.eta * direction)))
        self.history.append({"lambda": self.lam, "gap": gap})
        return self.lam
        
    def joint_loss(self, l_bob, l_eve):
        return l_bob + torch.abs(l_eve - self.lam)

# ─────────────────────────────────────────────────────────────────
# MODULES
# ─────────────────────────────────────────────────────────────────
class SemanticEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc   = PositionalEncoding(d_model, dropout=dropout)
        enc_layer      = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.encoder   = nn.TransformerEncoder(enc_layer, num_layers)
        self.d_model   = d_model

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        return self.encoder(x, mask=src_mask, src_key_padding_mask=src_key_padding_mask)

class Encryptor(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.proj     = nn.Linear(d_model * 2, d_model)
        enc_layer     = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.encoder  = nn.TransformerEncoder(enc_layer, num_layers)
        self.mask_gen = nn.Linear(d_model, d_model)

    def forward(self, features, key_emb):
        key_expanded = key_emb.mean(dim=1, keepdim=True).expand_as(features)
        x = torch.cat([features, key_expanded], dim=-1)
        x = self.proj(x)
        x = self.encoder(x)
        mask = torch.sigmoid(self.mask_gen(x))
        return x * mask

class ChannelEncoder(nn.Module):
    def __init__(self, d_model: int = 128, channel_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Linear(256, channel_dim))
    def forward(self, x): return self.net(x)

class ChannelDecoder(nn.Module):
    def __init__(self, channel_dim: int = 16, d_model: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channel_dim, 256), nn.ReLU(), nn.Linear(256, d_model))
    def forward(self, x): return self.net(x)

class Decryptor(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.proj     = nn.Linear(d_model * 2, d_model)
        dec_layer     = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.decoder  = nn.TransformerDecoder(dec_layer, num_layers)

    def forward(self, ciphertext, key_emb, tgt):
        key_expanded = key_emb.mean(dim=1, keepdim=True).expand_as(ciphertext)
        memory       = self.proj(torch.cat([ciphertext, key_expanded], dim=-1))
        return self.decoder(tgt, memory)

class SemanticDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc   = PositionalEncoding(d_model, dropout=dropout)
        dec_layer      = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.decoder   = nn.TransformerDecoder(dec_layer, num_layers)
        self.predict   = nn.Linear(d_model, vocab_size)
        self.d_model   = d_model

    def forward(self, memory, tgt, tgt_mask=None, tgt_key_padding_mask=None):
        tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_enc(tgt_emb)
        if tgt_mask is None: tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_key_padding_mask)
        return F.log_softmax(self.predict(out), dim=-1)

class WirelessChannel(nn.Module):
    def __init__(self, channel_type: str = "AWGN"):
        super().__init__()
        self.channel_type = channel_type

    def forward(self, x, snr_db: float = 12.0):
        snr_linear = 10 ** (snr_db / 10)
        signal_pwr = x.pow(2).mean()
        noise_std  = (signal_pwr / snr_linear).sqrt()
        noise      = torch.randn_like(x) * noise_std
        return x + noise

# ─────────────────────────────────────────────────────────────────
# SECUREDSC SYSTEM (MODEL C - ADAPTIVE LAMBDA ONLY)
# ─────────────────────────────────────────────────────────────────
class SecureDSC_C(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128,
                 channel_dim: int = 16, key_dim: int = 64,
                 nhead: int = 8, num_layers: int = 4):
        super().__init__()
        self.sem_encoder    = SemanticEncoder(vocab_size, d_model, nhead, num_layers)
        self.encryptor      = Encryptor(d_model, nhead, num_layers)
        self.ch_encoder     = ChannelEncoder(d_model, channel_dim)
        self.ch_decoder     = ChannelDecoder(channel_dim, d_model)
        self.decryptor      = Decryptor(d_model, nhead, num_layers)
        self.sem_decoder    = SemanticDecoder(vocab_size, d_model, nhead, num_layers)
        self.key_proj       = nn.Sequential(nn.Linear(key_dim, d_model), nn.Tanh())
        self.eve_ch_dec     = ChannelDecoder(channel_dim, d_model)
        self.eve_decryptor  = Decryptor(d_model, nhead, num_layers)
        self.eve_sem_dec    = SemanticDecoder(vocab_size, d_model, nhead, num_layers)
        self.channel        = WirelessChannel("AWGN")
        
        self.lambda_sched   = AdaptiveLambdaScheduler()
        self.d_model        = d_model

    def _key_embedding(self, key_vec):
        return self.key_proj(key_vec).unsqueeze(1)

    def forward_alice(self, src, key_a, snr_db=12.0):
        key_emb = self._key_embedding(key_a)
        feat    = self.sem_encoder(src)
        cipher  = self.encryptor(feat, key_emb)
        sym     = self.ch_encoder(cipher)
        y_hat   = self.channel(sym, snr_db)
        y_bar   = self.channel(sym, snr_db)
        return y_hat, y_bar

    def forward_bob(self, y_hat, key_b, tgt):
        key_emb  = self._key_embedding(key_b)
        feat_hat = self.ch_decoder(y_hat)
        feat_dec = self.decryptor(feat_hat, key_emb, feat_hat)
        return self.sem_decoder(feat_dec, tgt)

    def forward_eve(self, y_bar, tgt, random_key):
        rnd_emb  = self._key_embedding(random_key)
        feat_bar = self.eve_ch_dec(y_bar)
        feat_dec = self.eve_decryptor(feat_bar, rnd_emb, feat_bar)
        return self.eve_sem_dec(feat_dec, tgt)

    def forward(self, src, tgt, key_a, key_eve, snr_db=12.0):
        y_hat, y_bar = self.forward_alice(src, key_a, snr_db)
        bob_logits = self.forward_bob(y_hat, key_a, tgt)
        eve_logits = self.forward_eve(y_bar, tgt, key_eve)
        return bob_logits, eve_logits

    @torch.no_grad()
    def autoregressive_decode(self, y_received, key_b, max_len, sos_token):
        device = y_received.device
        key_emb = self._key_embedding(key_b)
        feat = self.ch_decoder(y_received)
        memory = self.decryptor(feat, key_emb, feat)
        B = y_received.size(0)
        generated = torch.full((B, 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.sem_decoder(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    @torch.no_grad()
    def autoregressive_decode_eve(self, y_received, random_key, max_len, sos_token):
        device = y_received.device
        B = y_received.size(0)
        rnd_emb = self._key_embedding(random_key)
        feat = self.eve_ch_dec(y_received)
        memory = self.eve_decryptor(feat, rnd_emb, feat)
        generated = torch.full((B, 1), sos_token, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            logits = self.eve_sem_dec(memory, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated
