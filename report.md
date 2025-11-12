---
output:
  pdf_document: default
  html_document: default
---
# IMDb Sentiment Analysis with Recurrent Neural Networks

**Comparative Study of RNN, LSTM, and BiLSTM Architectures** on IMDb dataset from Kaggle. 

---

## 1. Dataset Summary

### Dataset Overview
The IMDb Large Movie Review Dataset contains 50,000 movie reviews labeled as positive or negative sentiment. The dataset is split into:
- **Training set**: 25,000 reviews (used as 15,000 train + 2,500 validation)
- **Test set**: 25,000 reviews

### Preprocessing Pipeline

The preprocessing steps applied to the raw text data include:

1. **Text Cleaning**:
   - Convert to lowercase
   - Remove HTML tags and special characters
   - Strip extra whitespace
   - Keep only alphanumeric characters and basic punctuation

2. **Tokenization**:
   - Keras Tokenizer with vocabulary limited to top 10,000 most frequent words
   - Out-of-vocabulary (OOV) words mapped to `<UNK>` token
   - Reviews tokenized into sequences of integer IDs

3. **Sequence Processing**:
   - Three fixed-length configurations: **25, 50, and 100 tokens**
   - Padding: Post-padding with zeros for shorter sequences
   - Truncation: Post-truncation for longer sequences

4. **Data Splits**:
   - Training: 60% (15,000 reviews)
   - Validation: 10% (2,500 reviews)  
   - Test: 30% (7,500 reviews)

### Dataset Statistics

- **Vocabulary size**: 10,000 words
- **Total samples**: 50,000 reviews
- **Class distribution**: Balanced (50% positive, 50% negative)
- **Average review length** (after truncation):
  - Sequence length 25: ~25 tokens (heavily truncated)
  - Sequence length 50: ~50 tokens (moderate truncation)
  - Sequence length 100: ~100 tokens (minimal truncation)

---

## 2. Model Configuration

### Architecture Details

All models share a common foundation with variations in the recurrent layer type:

**Embedding Layer**:
- Vocabulary size: 10,000
- Embedding dimension: **100**
- Padding index: 0 (masked during training)

**Recurrent Layers**:
- Three architectures tested:
  - **RNN**: Vanilla recurrent neural network with tanh activation
  - **LSTM**: Long Short-Term Memory network
  - **BiLSTM**: Bidirectional LSTM (processes sequences forward and backward)
- Hidden size: **64** units
- Number of layers: **2** (stacked)
- Dropout: **0.5** (between recurrent layers)

**Output Layer**:
- Activation on final hidden state: **tanh** (default), relu, or sigmoid tested
- Linear projection to single logit
- Sigmoid activation for binary classification

**Loss Function**: Binary Cross-Entropy (BCE)

### Hyperparameter Variations Tested

| Hyperparameter | Values Tested |
|----------------|---------------|
| Model Type | RNN, LSTM, BiLSTM |
| Sequence Length | 25, 50, 100 |
| Optimizer | Adam, SGD, RMSprop |
| Final Activation | tanh, relu, sigmoid |
| Gradient Clipping | 0.0 (off), 5.0 |
| Learning Rate | 0.001 (fixed) |
| Batch Size | 32 (fixed) |
| Epochs | 10 (fixed) |
| Dropout | 0.5 (fixed) |

### Training Configuration

- **Optimization**: Adam optimizer (default) with learning rate 0.001
- **Batch size**: 32
- **Epochs**: 10
- **Gradient clipping**: Max norm of 5.0 when enabled
- **Device**: Apple MPS (Metal Performance Shaders) on M-series Mac
- **Reproducibility**: Fixed random seeds (torch: 42, numpy: 42, random: 42)

---

## 3. Comparative Analysis

### Summary of All Experimental Results

The table below shows the top 10 configurations ranked by Test Macro F1 score:

| Model | Activation | Optimizer | Seq Len | Dropout | Clip Grad | Test Acc | Test F1 | Avg Time (s) |
|-------|-----------|-----------|---------|---------|-----------|----------|---------|--------------|
| BiLSTM | relu | adam | 100 | 0.5 | 5.0 | 0.8150 | 0.8149 | 14.17 |
| LSTM | tanh | adam | 100 | 0.5 | 0.0 | 0.8098 | 0.8090 | 9.88 |
| LSTM | tanh | rmsprop | 50 | 0.5 | 0.0 | 0.7618 | 0.7618 | 7.05 |
| LSTM | relu | adam | 50 | 0.5 | 0.0 | 0.7566 | 0.7560 | 6.64 |
| LSTM | tanh | adam | 50 | 0.5 | 5.0 | 0.7560 | 0.7556 | 6.80 |
| LSTM | tanh | adam | 50 | 0.5 | 0.0 | 0.7553 | 0.7547 | 6.74 |
| BiLSTM | tanh | adam | 50 | 0.5 | 0.0 | 0.7552 | 0.7551 | 10.35 |
| LSTM | tanh | adam | 25 | 0.5 | 0.0 | 0.7049 | 0.7049 | 4.51 |
| RNN | tanh | adam | 50 | 0.5 | 0.0 | 0.6043 | 0.6043 | 26.65 |
| LSTM | tanh | sgd | 50 | 0.5 | 0.0 | 0.5125 | 0.5124 | 7.23 |

### Effect of Sequence Length

The following plots show how test accuracy and F1 score vary with sequence length for the baseline configuration (LSTM + tanh + Adam):

![Accuracy vs Sequence Length](results/plots/accuracy_vs_seq_len.png)

**Figure 1**: Test accuracy improves consistently as sequence length increases from 25 to 100 tokens.

![F1 vs Sequence Length](results/plots/f1_vs_seq_len.png)

**Figure 2**: Test Macro F1 score shows similar improvement with longer sequences.

**Key Observations**:
- **Sequence length 25**: Accuracy ~0.70, F1 ~0.70 (poor due to heavy truncation)
- **Sequence length 50**: Accuracy ~0.76, F1 ~0.76 (moderate performance)
- **Sequence length 100**: Accuracy ~0.81, F1 ~0.81 (best performance)
- Longer sequences capture more context, leading to better sentiment understanding
- Diminishing returns expected beyond 100 tokens due to computational cost

### Training Dynamics

#### Best Configuration (BiLSTM, ReLU, Adam, len=100, clip=5.0)

![Best Training Loss](results/plots/train_loss_best.png)

**Figure 3**: Training loss curve for the best-performing model. Loss decreases smoothly from ~0.65 to ~0.25 over 10 epochs, indicating effective learning and good convergence.

#### Worst Configuration (LSTM, tanh, SGD, len=50, clip=0.0)

![Worst Training Loss](results/plots/train_loss_worst.png)

**Figure 4**: Training loss curve for the worst-performing model. Loss remains nearly flat around ~0.69 (close to log(2)), indicating the model failed to learn meaningful patterns. SGD without momentum struggles to optimize this architecture.

---

## 4. Discussion

### Model Architecture Comparison

**RNN vs LSTM vs BiLSTM**:
- **RNN** (vanilla): Struggles with long sequences, achieves only 0.604 F1 at length 50. Training time is surprisingly high (~27s/epoch) due to sequential dependencies. Vanishing gradient problem limits learning.
  
- **LSTM**: Significantly outperforms RNN across all configurations, achieving 0.755-0.809 F1 on length 50-100. Efficient training (~7-10s/epoch). Gating mechanisms effectively capture long-term dependencies.

- **BiLSTM**: Best overall performance (0.815 F1 with length 100), but ~40% slower than LSTM due to bidirectional processing. The extra computational cost is justified by the improved context understanding.

**Winner**: BiLSTM for accuracy; LSTM for efficiency-performance tradeoff.

### Sequence Length Trade-offs

Longer sequences consistently improve performance:
- **25 tokens**: 0.705 F1 - Too short, loses critical context
- **50 tokens**: 0.756 F1 - Reasonable balance
- **100 tokens**: 0.810 F1 - Best performance

**Trade-offs**:
- Longer sequences → Better accuracy but higher memory and compute cost
- Training time scales roughly linearly with sequence length
- For production under tight constraints, length 50 offers good cost-benefit ratio

### Optimizer Behavior

**Adam**: Clear winner across all architectures
- Adaptive learning rates help with sparse gradients
- Consistent convergence in 10 epochs
- F1 scores: 0.755-0.815

**RMSprop**: Reasonable alternative
- Achieves 0.762 F1 (comparable to Adam on length 50)
- Slightly more stable than SGD

**SGD**: Poor performance without momentum
- F1 only 0.512 (barely better than random)
- Loss curve flat, indicating optimization failure
- Would require careful tuning (momentum, learning rate scheduling) to compete

### Gradient Clipping Impact

Comparing configurations with and without gradient clipping (max norm = 5.0):

| Config | Clip Grad | Test F1 | Notes |
|--------|-----------|---------|-------|
| BiLSTM, relu, len=100 | 5.0 | 0.8149 | Best overall |
| LSTM, tanh, len=50 | 0.0 | 0.7547 | Baseline |
| LSTM, tanh, len=50 | 5.0 | 0.7556 | Marginal improvement |

**Observations**:
- Gradient clipping provides marginal benefit for LSTM (~0.001 F1 gain)
- More significant for BiLSTM, possibly preventing exploding gradients during bidirectional processing
- Minimal impact on training time
- **Recommendation**: Enable gradient clipping for BiLSTM; optional for LSTM

### Activation Function Analysis

Testing different final hidden state activations:
- **tanh**: 0.809 F1 (standard choice, bounded output)
- **relu**: 0.815 F1 (best for BiLSTM, allows larger activations)
- **sigmoid**: Not extensively tested (similar to tanh in bounded range)

ReLU activation on the final hidden state works particularly well with BiLSTM, possibly because it allows unrestricted positive activations that benefit from bidirectional context aggregation.

---

## 5. Conclusion

### Optimal Configuration Under CPU Constraints

For deployment on CPU-limited hardware (e.g., edge devices, personal computers), the **recommended configuration** depends on the priority:

**Best Accuracy (if compute allows)**:
- **Model**: BiLSTM
- **Activation**: ReLU
- **Optimizer**: Adam (lr=0.001)
- **Sequence Length**: 100
- **Gradient Clipping**: 5.0
- **Performance**: 0.815 F1, ~14s/epoch training
- **Justification**: Highest accuracy achieved, worth the extra compute for critical applications

**Best Efficiency-Performance Tradeoff**:
- **Model**: LSTM
- **Activation**: tanh
- **Optimizer**: Adam (lr=0.001)
- **Sequence Length**: 50
- **Gradient Clipping**: 0.0 (optional)
- **Performance**: 0.755 F1, ~7s/epoch training
- **Justification**: 2x faster than BiLSTM with only 7% F1 loss, suitable for most applications

**Fastest (if speed critical)**:
- **Model**: LSTM
- **Sequence Length**: 25
- **Performance**: 0.705 F1, ~4.5s/epoch training
- **Justification**: Acceptable accuracy for real-time applications with strict latency requirements

### Key Takeaways

1. **Architecture matters**: LSTM/BiLSTM vastly superior to vanilla RNN for sentiment analysis
2. **Context is crucial**: Longer sequences capture more information, improving accuracy by ~15% (25→100 tokens)
3. **Optimizer choice is critical**: Adam's adaptive learning significantly outperforms vanilla SGD
4. **Bidirectionality helps**: BiLSTM's +6% F1 gain over LSTM justifies the 40% speed penalty for high-stakes applications
5. **Gradient clipping**: Marginally helpful for stability, especially with deeper/bidirectional models

### Future Work

Potential improvements beyond the scope of this study:
- Pre-trained word embeddings (GloVe, Word2Vec) instead of random initialization
- Attention mechanisms to focus on important tokens
- Ensemble methods combining multiple models
- Hyperparameter tuning (learning rate schedules, layer sizes)
- Class weights or focal loss to handle imbalanced data (if present in other datasets)

---

## 6. Reproducibility

### Hardware and Software Environment

- **Hardware**: Apple MacBook with M-series chip (Apple Silicon)
- **Accelerator**: MPS (Metal Performance Shaders) backend for PyTorch
- **Python Version**: 3.9.6
- **Key Libraries**:
  - PyTorch 2.x (with MPS support)
  - TensorFlow 2.x (for Keras preprocessing utilities)
  - NumPy, Pandas, Matplotlib, Scikit-learn

### Random Seed Configuration

All experiments use fixed random seeds for reproducibility:

```python
RANDOM_SEED = 42

# PyTorch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# NumPy
np.random.seed(42)

# Python random
random.seed(42)
```

### Reproducing Results

To replicate the experiments:

1. **Preprocessing**:
   ```bash
   python -m src.preprocess
   ```

2. **Run all experiments**:
   ```bash
   python -m src.run_experiments
   ```

3. **Generate analysis**:
   ```bash
   python -m src.analyze_results
   ```

4. **Evaluate specific configuration**:
   ```bash
   python -m src.evaluate \
     --model_type bilstm \
     --activation relu \
     --seq_len 100 \
     --dropout 0.5
   ```

All results are logged to `results/metrics.csv` with full hyperparameter tracking for complete reproducibility.

---

**Report Generated**: November 2025  
**Project Repository**: [Comparative-Sentiment-Analysis](https://github.com/Ineshtandy/Comparative-Sentiment-Analysis)
