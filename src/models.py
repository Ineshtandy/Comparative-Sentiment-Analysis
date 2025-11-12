import torch
import torch.nn as nn


# --------- Activation helper ---------

def get_activation(name: str):
    """
    Map string to activation module or identity.
    Used on the final hidden representation before the output layer.
    """
    name = (name or "").lower()
    if name == "relu":
        return nn.ReLU()
    elif name == "tanh":
        return nn.Tanh()
    elif name == "sigmoid":
        # Note: final layer already uses sigmoid for probability.
        # Using another sigmoid before that is unusual but allowed by assignment.
        return nn.Sigmoid()
    elif name in ["", "none", "identity"]:
        return nn.Identity()
    else:
        raise ValueError(f"Unsupported activation: {name}")


# --------- Base classifier ---------

class BaseRNNClassifier(nn.Module):
    """
    Common scaffold:
      - Embedding
      - RNN/LSTM/BiLSTM (implemented in subclass)
      - Dropout
      - Fully-connected -> sigmoid

    Forward input:
      x: LongTensor of shape (batch_size, seq_len)

    Output:
      probs: FloatTensor of shape (batch_size,) with values in [0, 1]
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "tanh",
        pad_idx: int = 0,
        bidirectional: bool = False,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )

        # rnn_layer is defined in subclass: self.rnn
        self.rnn = self._build_rnn()

        # how many directions for final hidden representation
        self.num_directions = 2 if bidirectional else 1

        # activation on top of pooled hidden state
        self.activation = get_activation(activation)

        # dropout before final linear layer
        self.dropout = nn.Dropout(dropout)

        # final classifier
        self.fc = nn.Linear(self.hidden_size * self.num_directions, 1)
        self.out = nn.Sigmoid()

    def _build_rnn(self):
        """
        Implemented in subclasses to return:
        - nn.RNN or nn.LSTM with correct dimensions.
        """
        raise NotImplementedError

    def forward(self, x):
        """
        x: (batch_size, seq_len)
        """
        # (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)

        # RNN/LSTM expects (seq_len, batch_size, embedding_dim)
        embedded = embedded.transpose(0, 1)

        # out: (seq_len, batch, num_directions * hidden_size)
        # h_n: (num_layers * num_directions, batch, hidden_size)
        # for LSTM: (h_n, c_n)
        out, hidden = self.rnn(embedded)

        # ---- Get final hidden representation ----
        if isinstance(self.rnn, nn.LSTM):
            h_n, _ = hidden
        else:
            h_n = hidden

        # h_n shape: (num_layers * num_directions, batch, hidden_size)
        # We take the last layer's hidden state from each direction.
        # Last layer index range:
        #   directions for last layer are:
        #   [(num_layers-1)*num_directions .. num_layers*num_directions - 1]
        start = (self.num_layers - 1) * self.num_directions
        end = self.num_layers * self.num_directions
        last_layer_h = h_n[start:end]  # (num_directions, batch, hidden_size)

        # If bidirectional: concat forward & backward
        # Result: (batch, hidden_size * num_directions)
        last_layer_h = last_layer_h.transpose(0, 1).contiguous()
        last_layer_h = last_layer_h.view(last_layer_h.size(0), -1)

        # activation + dropout + fc + sigmoid
        h_act = self.activation(last_layer_h)
        h_drop = self.dropout(h_act)
        logits = self.fc(h_drop).squeeze(1)
        probs = self.out(logits)

        return probs


# --------- Concrete models ---------

class RNNClassifier(BaseRNNClassifier):
    """
    Vanilla RNN-based classifier.
    Uses nn.RNN with configurable num_layers, hidden_size, bidirectional.
    """

    def _build_rnn(self):
        return nn.RNN(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
            nonlinearity="tanh",  # internal RNN non-linearity; outer activation still configurable
        )


class LSTMClassifier(BaseRNNClassifier):
    """
    LSTM-based classifier.
    """

    def _build_rnn(self):
        return nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )


class BiLSTMClassifier(LSTMClassifier):
    """
    Bi-directional LSTM.
    Just LSTM with bidirectional=True.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "tanh",
        pad_idx: int = 0,
    ):
        super().__init__(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
            bidirectional=True,
        )


# --------- Factory ---------

def build_model(
    model_type: str,
    vocab_size: int,
    embedding_dim: int = 100,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
    activation: str = "tanh",
    pad_idx: int = 0,
):
    """
    Convenience factory for train.py.

    model_type: 'rnn', 'lstm', 'bilstm'
    """
    model_type = model_type.lower()
    if model_type == "rnn":
        return RNNClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
            bidirectional=False,
        )
    elif model_type == "lstm":
        return LSTMClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
            bidirectional=False,
        )
    elif model_type in ["bilstm", "bi-lstm", "bi_lstm"]:
        return BiLSTMClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
