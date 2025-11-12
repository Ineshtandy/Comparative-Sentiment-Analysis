from types import SimpleNamespace

from src.train import train_one_config

# 10 distinct experiment configurations
EXPERIMENTS = [
    # 1: Baseline LSTM, short seq
    dict(model_type="lstm",  activation="tanh",  optimizer="adam",    seq_len=25,  dropout=0.5, clip_grad=0.0),
    # 2: Baseline LSTM, medium seq
    dict(model_type="lstm",  activation="tanh",  optimizer="adam",    seq_len=50,  dropout=0.5, clip_grad=0.0),
    # 3: Baseline LSTM, long seq
    dict(model_type="lstm",  activation="tanh",  optimizer="adam",    seq_len=100, dropout=0.5, clip_grad=0.0),

    # 4: Activation variation (ReLU)
    dict(model_type="lstm",  activation="relu",  optimizer="adam",    seq_len=50,  dropout=0.5, clip_grad=0.0),

    # 5: Optimizer variation (RMSProp)
    dict(model_type="lstm",  activation="tanh",  optimizer="rmsprop", seq_len=50,  dropout=0.5, clip_grad=0.0),

    # 6: Optimizer variation (SGD)
    dict(model_type="lstm",  activation="tanh",  optimizer="sgd",     seq_len=50,  dropout=0.5, clip_grad=0.0),

    # 7: Architecture variation (vanilla RNN)
    dict(model_type="rnn",   activation="tanh",  optimizer="adam",    seq_len=50,  dropout=0.5, clip_grad=0.0),

    # 8: Architecture variation (BiLSTM)
    dict(model_type="bilstm", activation="tanh", optimizer="adam",    seq_len=50,  dropout=0.5, clip_grad=0.0),

    # 9: Gradient clipping on LSTM
    dict(model_type="lstm",  activation="tanh",  optimizer="adam",    seq_len=50,  dropout=0.5, clip_grad=5.0),

    # 10: Stronger model (BiLSTM + ReLU + long seq + clipping)
    dict(model_type="bilstm", activation="relu", optimizer="adam",    seq_len=100, dropout=0.5, clip_grad=5.0),
]


def main():
    base = dict(
        embedding_dim=100,
        hidden_size=64,
        num_layers=2,
        batch_size=32,
        epochs=10,          
        lr=1e-3,
        cpu=False,          
    )

    for i, cfg in enumerate(EXPERIMENTS, start=1):
        run_cfg = base.copy()
        run_cfg.update(cfg)

        # train_one_config expects an args-like object with attributes
        args = SimpleNamespace(**run_cfg)

        print("\n" + "=" * 80)
        print(f"Starting experiment {i}/{len(EXPERIMENTS)}:")
        for k, v in cfg.items():
            print(f"  {k}: {v}")
        print("=" * 80 + "\n")

        train_one_config(args)


if __name__ == "__main__":
    main()