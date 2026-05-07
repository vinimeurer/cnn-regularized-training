# DeepCNN-Training-Pipeline

Pipeline completo para treinamento e otimização de CNNs utilizando PyTorch, com foco em boas práticas de engenharia de software e técnicas modernas de regularização.

## Funcionalidades

- Treinamento modular de CNN
- Regularização completa:
  - Dropout
  - L2 (weight decay)
  - Batch Normalization
  - Data Augmentation
- Early Stopping para evitar overfitting
- Grid Search manual para tuning de hiperparâmetros
- Avaliação com validação e teste

## Tecnologias

- Python
- PyTorch
- Torchvision

## Estrutura

```
├── cnnmodel.py       # Definição da CNN
├── config.py         # Configurações de treino
├── earlystop.py      # Implementação de Early Stopping
├── cnn.py           # Pipeline principal + Grid Search
```

## Dataset

- MNIST (carregado automaticamente via torchvision)

## Objetivo

Demonstrar um pipeline de treinamento robusto e reproduzível, destacando:

- impacto de hiperparâmetros
- prevenção de overfitting
- organização de código para experimentação
