import numpy as np


def binary_accuracy(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    correct = (y_pred == y_true).sum()
    return correct / len(y_true)


def macro_f1_binary(y_true, y_prob, threshold=0.5):
    """
    Macro F1 for binary classification:
    F1_pos and F1_neg averaged.
    """
    y_pred = (y_prob >= threshold).astype(int)
    y_true = y_true.astype(int)

    # positive class = 1
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    # negative class = 0
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp_neg = fn   # pred 1 but true 0 is fp for pos, fn for neg
    fn_neg = fp   # pred 0 but true 1 is fn for pos, fp for neg

    def safe_f1(tp_, fp_, fn_):
        denom = (2 * tp_ + fp_ + fn_)
        if denom == 0:
            return 0.0
        return (2 * tp_) / denom

    f1_pos = safe_f1(tp, fp, fn)
    f1_neg = safe_f1(tn, fp_neg, fn_neg)

    return (f1_pos + f1_neg) / 2.0
