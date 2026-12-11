import os
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class LSTMSingleHead(nn.Module):
    def __init__(self, hidden_size, label_names, dropout):
        super().__init__()
        print("used singlehead classifier model")
        self.classifier = nn.ModuleDict()
        
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size // 2,
            bidirectional=True,
            num_layers=2,
            batch_first=True
        )
        
        self.classifier = nn.Sequential(
        nn.Linear(hidden_size, (hidden_size // 2)),
        nn.ReLU(),
        nn.LayerNorm(hidden_size // 2),
        nn.Dropout(dropout),
        nn.Linear((hidden_size // 2), len(label_names))  # Binary classification for each label (T,6)
        ) # nn.Sequentialは処理が上から下へ順番に流れる場合に，複数の層をまとめて書く関数
        
    def forward(self, hidden_states):
        # logits: (B, T, num_labels)を返す
        # single head
        lstm_outputs, _ = self.lstm(hidden_states)
        logits = self.classifier(lstm_outputs) # (B, T, C)
        return logits
    
class LSTMMultiHead(nn.Module):
    def __init__(self, hidden_size, label_names, dropout):
        super().__init__()
        print("used multihead classifier model")
        self.classifier = nn.ModuleDict()
        self.label_names = label_names
        
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size // 2,
            bidirectional=True,
            num_layers=2,
            batch_first=True
        )
        
        for label in self.label_names:
            self.classifier[label] = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.LayerNorm(hidden_size // 2 ),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1)  # Binary classification for each label
            )
        
    def forward(self, hidden_states, attention_mask=None):
        """
        multi head
        logits: (B, T, num_labels)を返す
        hidden_states: (B, T, D)
        attention_mask: (B, T)
        有効フレーム=1, 末尾のpadding=0
        """
        if attention_mask is None:
            lstm_outputs, _ = self.lstm(hidden_states)
        else:
            if attention_mask.shape != hidden_states.shape[:2]:
                raise ValueError("attention_maskとhidden_statesのshapeが一致していません.")

            mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool) # boolに変換
            lengths = mask.sum(dim=1)

            if (lengths == 0).any():
                raise ValueError("有効フレームが0の音声があります")

            # packは，先頭から有効フレームが連続する右paddingを想定
            expected_mask = (
                torch.arange(hidden_states.size(1), device=hidden_states.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            if not torch.equal(mask, expected_mask):
                raise ValueError("attention_maskは右paddingにしてください")

            packed = pack_padded_sequence(hidden_states, 
                                          lengths=lengths.cpu(),
                                          batch_first=True,
                                          enforce_sorted=False
                                          )

            packed_outputs, _ = self.lstm(packed)
            lstm_outputs, _ = pad_packed_sequence(
                packed_outputs,
                batch_first=True,
                total_length=hidden_states.size(1)
            )

            # logits = torch.cat([self.classifier[label](lstm_outputs) for label in self.label_names], dim=2)
        logits = {}
        for label, head in self.classifier.items():
            logits[label] = head(lstm_outputs) # (B, T, 1)
        # Convert logits to a single tensor
        logits = torch.cat([logits[label] for label in self.label_names], dim=2) # Cを1から5に連結, (B,T,C)
        return logits

class TransformerEncoder(nn.Module):
    def __init__(self, hidden_size, label_names, dropout, nhead=8):
        super().__init__()
        print("used ensamble model")
        self.classifier = nn.ModuleDict()
        self.label_names = label_names
        encoder_layer = nn.TransformerEncoderLayer(
            d_model = hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1,
        )
        
        self.linear = nn.Linear(hidden_size, len(label_names))
        
    def forward(self, x):
        output = self.transformer(x)
        logits = self.linear(output)
        return logits
    
class LinearEnsambleHead(nn.Module):
    def __init__(self, hidden_size, label_names, dropout):
        super().__init__()
        print("used ensamble linear model")
        self.classifier = nn.ModuleDict()
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(label_names))
        )
        
    def forward(self, x):
        logits = self.classifier(x)
        return logits

class LstmEnsambleHead(nn.Module):
    def __init__(self, hidden_size, label_names, dropout):
        super().__init__()
        print("used ensamble lstm model")
        self.classifier = nn.ModuleDict()
        
        self.lstm = nn.LSTM(
                hidden_size,
                hidden_size // 2,
                bidirectional=True,
                num_layers=1,
                batch_first=True
            )
        
        self.linear = nn.Linear((hidden_size // 2) * 2, len(label_names))
        
    def forward(self, x):
        output, _ = self.lstm(x)
        logits = self.linear(output)
        return logits