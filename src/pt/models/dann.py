import torchvision.models as models
import torch.nn as nn
from src.pt.models.reversal_gradient import reverse_gradient

class DANN(nn.Module):
    def __init__(self, num_classes=2):
        super(DANN, self).__init__()
        
        # 1. Extrator de Características (Backbone ResNet18)
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        num_features = resnet.fc.in_features
        
        # 2. Classificador de Tarefa (Câncer / Não Câncer)
        self.class_classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # 3. Classificador de Domínio (Fonte vs Alvo)
        self.domain_classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)  # 2 domínios
        )

    def forward(self, x, alpha=1.0):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        
        # Rota 1: Predição da Classe
        class_output = self.class_classifier(features)
        
        # Rota 2: Predição do Domínio com Reversão de Gradiente
        reverse_features = reverse_gradient(features, alpha)
        domain_output = self.domain_classifier(reverse_features)
        
        return class_output, domain_output