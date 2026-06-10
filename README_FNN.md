# Feedforward Neural Network for Language Modeling

PyTorch implementation of FNN language models (2-gram, 4-gram, 8-gram) on a pop lyrics corpus. Covers tokenization, vocabulary indexing, embedding layers, context-target pair generation, cross-entropy loss training, perplexity evaluation, and top-k text generation. | IBM AI0201EN

## Files

| File | Description |
|------|-------------|
| `FeedforwardNeuralNetwork_LanguageModel.ipynb` | Complete notebook |

## Architecture

```
Input indices → Embedding → Flatten → FC/ReLU → Dropout → FC/ReLU → FC → LogSoftmax
```

## Topics Covered

- Tokenization and vocabulary indexing
- Word embedding layers (`nn.Embedding`)
- Context-target pair generation for N-gram training
- FNN design with dropout regularisation
- Cross-entropy loss and Adam backpropagation
- Perplexity as a language model evaluation metric
- Top-k sampling with temperature for text generation

## Quick Start

```bash
pip install torch numpy matplotlib
jupyter notebook FeedforwardNeuralNetwork_LanguageModel.ipynb
```

## Results

| Model | Context window | Perplexity trend |
|-------|---------------|-----------------|
| 2-gram | 1 word | Converges fastest |
| 4-gram | 3 words | Balanced |
| 8-gram | 7 words | Richest context |

## Skills

`Python` `PyTorch` `NLP` `Language Modelling` `Neural Networks` `Embeddings` `Perplexity` `Text Generation` `Deep Learning` `Matplotlib`

---
**Author:** Jack Pumpuni Frimpong-Manso | [GitHub](https://github.com/pumpuni07) | [Portfolio](https://jackpumpunifrimpongmanso.base44.app)  
**Course:** IBM AI0201EN — Generative AI Engineering
