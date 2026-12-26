"""
Chapter 8: Unsupervised Learning Techniques
Fig. 8.3: PCA on a 13-feature wine dataset

Demonstrates dimensionality reduction with PCA:
- Standardizing features before PCA
- Explained variance of each principal component
- Cumulative variance for deciding how many components to keep
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def fit_pca():
    """Fit PCA on the wine data and return the variance percentages."""
    X = load_wine().data
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # PCA is sensitive to scale, so give every feature mean 0 and variance 1
    X_scaled = StandardScaler().fit_transform(X)

    # Keep all 13 components so we can see how the variance is spread
    pca = PCA(n_components=X.shape[1])
    pca.fit(X_scaled)

    explained = pca.explained_variance_ratio_ * 100
    cumulative = np.cumsum(explained)
    return explained, cumulative


def plot_variance(explained, cumulative):
    """Plot the variance per component and the running total."""
    components = np.arange(1, len(explained) + 1)

    plt.figure(figsize=(8, 5))
    plt.bar(components, explained, color="#2B579A", label="Per component")
    plt.plot(components, cumulative, "o-", color="#C00000", linewidth=2,
             markersize=8, label="Cumulative")
    plt.axhline(y=80, color="gray", linestyle=":", label="80% of variance")

    plt.title("PCA on a 13-feature wine dataset", fontsize=14, fontweight="bold")
    plt.xlabel("Principal component", fontsize=12)
    plt.ylabel("Percent of total variance", fontsize=12)
    plt.xticks(components)
    plt.ylim(0, 105)
    plt.legend(loc="center right")
    plt.tight_layout()

    os.makedirs("sample-outputs/chapter-08", exist_ok=True)
    plt.savefig("sample-outputs/chapter-08/pca_wine.png", dpi=150)
    print("\nFigure saved: sample-outputs/chapter-08/pca_wine.png")


if __name__ == "__main__":
    print("=" * 60)
    print("PCA: Explained Variance on the Wine Dataset")
    print("=" * 60)

    explained, cumulative = fit_pca()

    print("\n  Component  Variance  Cumulative")
    for i in range(len(explained)):
        print(f"  {i + 1:>9}  {explained[i]:>7.1f}%  {cumulative[i]:>9.1f}%")

    print(f"\n  First two components:  {cumulative[1]:.1f}% of total variance")
    print(f"  First five components: {cumulative[4]:.1f}% of total variance")

    plot_variance(explained, cumulative)
    plt.show()
