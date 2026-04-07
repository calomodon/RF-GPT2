import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from transformers import GPT2Model, GPT2Config, GPT2Tokenizer
import numpy as np
import os
import pickle
import math
from tqdm import tqdm


class RevIN(nn.Module):
    def __init__(self, num_features=1, eps=1e-5):
        super(RevIN, self).__init__()
        self.eps = eps
        self.mean = None
        self.stdev = None

    def forward(self, x, mode='norm'):
        x = x.unsqueeze(1)
        if mode == 'norm':
            self.mean = torch.mean(x, dim=-1, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
        elif mode == 'denorm':
            x = (x * self.stdev) + self.mean
        return x.squeeze(1)

class CrossModalityAlignment(nn.Module):
    def __init__(self, d_model, num_prototypes=8, num_heads=4, dropout=0.1):
        super(CrossModalityAlignment, self).__init__()
        self.prototype_vectors = nn.Parameter(torch.randn(num_prototypes, d_model))

        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x_enc):
        batch_size = x_enc.size(0)
        prototypes_expanded = self.prototype_vectors.unsqueeze(0).expand(batch_size, -1, -1)

        attn_output, _ = self.cross_attn(
            query=x_enc,
            key=prototypes_expanded,
            value=prototypes_expanded
        )

        output = self.norm(x_enc + self.dropout(attn_output))
        return output

class SpectrumLLMClassifier(nn.Module):
    def __init__(self, num_classes=8, patch_size=256, d_model=768):
        super(SpectrumLLMClassifier, self).__init__()
        
        self.patch_size = patch_size
        self.d_model = d_model
        
        self.revin = RevIN(num_features=1)
        self.patch_embedding = nn.Conv1d(
            in_channels=1,          # 单通道信号
            out_channels=d_model,   # 嵌入维度
            kernel_size=patch_size, # 块大小
            stride=patch_size//2,   # 50%重叠
            padding=0
        )

        max_patches = (6552 // (patch_size//2)) + 1  # 最大patch数量


        self.position_embedding = self._create_sinusoidal_position_embedding(max_patches, d_model)

        self.spectrum_proj = nn.Linear(d_model, d_model)
        
        gpt2_config = GPT2Config.from_pretrained('./gpt2')
        gpt2_config.num_hidden_layers = 6  
        
        self.gpt2 = GPT2Model.from_pretrained(
            './gpt2',
            trust_remote_code=True,
            local_files_only=True,
            config=gpt2_config,
        )

        for param in self.gpt2.parameters():
            param.requires_grad = False

        self.alignment = CrossModalityAlignment(
            d_model=d_model,
            num_prototypes=num_classes,
            num_heads=4
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

    def _create_sinusoidal_position_embedding(self, max_len, d_model):

        # 创建位置索引 [0, 1, 2, ..., max_len-1]
        position = torch.arange(max_len).unsqueeze(1)  # [max_len, 1]

        # 计算分母项：10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # [d_model/2]

        # 初始化位置编码矩阵
        pos_embed = torch.zeros(max_len, d_model)  # [max_len, d_model]

        # 偶数维度使用sin函数
        pos_embed[:, 0::2] = torch.sin(position * div_term)  # [max_len, d_model/2]

        # 奇数维度使用cos函数
        pos_embed[:, 1::2] = torch.cos(position * div_term)  # [max_len, d_model/2]

        # 添加batch维度，返回 [1, max_len, d_model]
        return pos_embed.unsqueeze(0)

    def _get_relative_position_bias(self, seq_len):
        return self.relative_position_bias[:seq_len, :seq_len]

    def forward(self, x, prompt_embeds):

        x = self.revin(x, mode='norm')

        x_conv = x.unsqueeze(1)
        z_i = self.patch_embedding(x_conv)
        z_i = z_i.transpose(1, 2)
        batch_size, num_patches, _ = z_i.shape

        # 应用位置编码
        pos_embed = self.position_embedding[:, :num_patches, :].cuda()
        z_i = z_i + pos_embed


        z_i = self.spectrum_proj(z_i)  
        z_tilde = self.alignment(z_i) 
        combined_inputs = torch.cat([prompt_embeds, z_tilde], dim=1)

        # if combined_inputs.size(1) > 1024:
        #     combined_inputs = combined_inputs[:, -1024:, :]

        outputs = self.gpt2(inputs_embeds=combined_inputs)
        last_hidden = outputs.last_hidden_state[:, -1, :] # 获取序列特征
        
        logits = self.classifier(last_hidden)
        return logits

class PromptManager:
    def __init__(self, device):

        self.tokenizer = GPT2Tokenizer.from_pretrained(
            './gpt2',
            trust_remote_code=True,
            local_files_only=True
        )
        self.device = device

        self.base_template = (
            "Dataset description: Cross-domain RF signals. "
            "Context: Data collected from {receiver}. "
            "Task: Identify transmitter ID from known transmitters. "
            "Statistics: Normalized by RevIN."
        )

    def get_prefix_embeds(self, batch_size, gpt2_model, receiver_info="Default_Receiver"):
        text = self.base_template.format(receiver=receiver_info)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            wte = gpt2_model.get_input_embeddings()
            prompt_embeds = wte(inputs.input_ids)
        return prompt_embeds.repeat(batch_size, 1, 1)

def train_lora_spectrum(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SpectrumLLMClassifier(
        num_classes=config['num_classes'],
        patch_size=config['patch_size']
    ).to(device)
    
    prompt_manager = PromptManager(device)
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config['lr'])
    criterion = nn.CrossEntropyLoss()

    train_loader = load_lora_dataset('processed_datasets/train_dataset.pkl', config['batch_size'])
    val_loader = load_lora_dataset('processed_datasets/val_dataset.pkl', config['batch_size'])

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for signals, labels in pbar:
            signals, labels = signals.to(device), labels.to(device)
            
            prompt_embeds = prompt_manager.get_prefix_embeds(
                signals.size(0), 
                model.gpt2, 
                receiver_info="Receiver_Node_A"
            )
            
            optimizer.zero_grad()
            logits = model(signals, prompt_embeds)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 计算训练批次准确率
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                batch_acc = (preds == labels).float().mean().item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{batch_acc:.3f}'})
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")

        # 计算训练准确率
        model.eval()
        train_correct = 0
        train_total = 0
        with torch.no_grad():
            for signals, labels in train_loader:
                signals, labels = signals.to(device), labels.to(device)
                prompt_embeds = prompt_manager.get_prefix_embeds(signals.size(0), model.gpt2)
                logits = model(signals, prompt_embeds)
                preds = logits.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)
        train_acc = train_correct / train_total
        print(f"Train Accuracy: {train_acc*100:.2f}%")

        if val_loader:
            model.eval()
            val_preds = []
            val_labels = []
            with torch.no_grad():
                for signals, labels in val_loader:
                    signals, labels = signals.to(device), labels.to(device)
                    prompt_embeds = prompt_manager.get_prefix_embeds(signals.size(0), model.gpt2)
                    logits = model(signals, prompt_embeds)
                    preds = logits.argmax(dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())

            acc = np.mean(np.array(val_preds) == np.array(val_labels))
            print(f"Val Accuracy: {acc*100:.2f}%")

def load_lora_dataset(path, batch_size):
    if not os.path.exists(path):
        signals = torch.randn(100, 6552)
        labels = torch.randint(0, 8, (100,))
        return DataLoader(TensorDataset(signals, labels), batch_size=batch_size)

    with open(path, 'rb') as f:
        data = pickle.load(f)

    signals = torch.tensor(data['data'], dtype=torch.float32)
    labels = torch.tensor(data['labels'], dtype=torch.long) - 31  # tx31->0, tx32->1, tx33->2

    return DataLoader(TensorDataset(signals, labels), batch_size=batch_size, shuffle=True)

if __name__ == "__main__":
    config = {
        'num_classes': 3,      # tx31, tx32, tx33
        'batch_size': 8,       # 减小batch_size提高收敛
        'patch_size': 256,
        'epochs': 15,          # 适当减少epoch
        'lr': 3e-4             # 提高学习率
    }
    
    train_lora_spectrum(config)