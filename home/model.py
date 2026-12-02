import torch
import torch.nn as nn
import torchvision.models as models


class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        # Load a pretrained ResNet-50 backbone and freeze its weights.
        resnet = models.resnet50(pretrained=True)
        for param in resnet.parameters():
            param.requires_grad_(False)

        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.embed = nn.Linear(resnet.fc.in_features, embed_size)

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)
        features = self.embed(features)
        return features


class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers

        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        # Accept either (batch_size, embed_size) or (batch_size, 1, embed_size).
        if features.dim() == 2:
            features = features.unsqueeze(1)

        captions = captions[:, :-1]
        embeddings = self.embed(captions)
        inputs = torch.cat((features, embeddings), dim=1)
        lstm_out, _ = self.lstm(inputs)
        outputs = self.linear(lstm_out)
        return outputs

    # https://knowledge.udacity.com/questions/209408#209560
    def sample(self, inputs, states=None, max_len=20):
        caption = []
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(1)

        for i in range(max_len):
            lstm_out, states = self.lstm(inputs, states)
            outputs = self.linear(lstm_out).squeeze(1)
            wordid = outputs.argmax(dim=1)
            token_id = wordid.item()
            caption.append(token_id)

            if token_id == 1:
                break

            inputs = self.embed(wordid.view(1, 1))

        return caption