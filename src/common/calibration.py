"""
Confidence calibration shared by all diagnostic agents.

The self-awareness module (proposal Section 11.4) acts on each agent's confidence
score: peer consultation below 0.7, model switching after repeated low confidence.
Those thresholds only mean something if the confidence is calibrated, so every
agent fits a temperature on its validation set and reports expected calibration
error (ECE) before and after.
"""
import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits, labels, max_iter=200):
    """Temperature scaling (Guo et al., 2017). logits: (N, C) tensor, labels: (N,) long tensor."""
    logits, labels = logits.detach().float(), labels.detach().long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def expected_calibration_error(probs, labels, n_bins=15):
    """probs: (N, C) numpy, labels: (N,) numpy. Returns (ece, bin_table)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(acc - c)
            table.append((float(lo), float(hi), int(m.sum()), float(acc), float(c)))
    return float(ece), table


def reliability_plot(bins_before, bins_after, path, title="Reliability"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888", label="Perfect")
    for bins, name, color in ((bins_before, "Uncalibrated", "#c0504d"),
                              (bins_after, "Temperature-scaled", "#2f6db5")):
        if bins:
            ax.plot([b[4] for b in bins], [b[3] for b in bins], marker="o", lw=1.5,
                    color=color, label=name)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
