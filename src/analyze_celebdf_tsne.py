# Phantom Lens Research Framework
# Developer: Miheer Satish Kulkarni | IIIT Nagpur | 2026
# All Rights Reserved

"""
Phantom Lens — Celeb-DF v2 Distribution Analysis via t-SNE

Compares 4 groups in the 24-dim physics feature space:
  1. Train-Real  : real videos from FF++ / CelebVHQ (training distribution)
  2. Train-Fake  : fake videos from FF++ (training distribution)
  3. CelebDF-Real: real videos from Celeb-DF v2 (unseen domain)
  4. CelebDF-Fake: fake videos from Celeb-DF v2 (unseen domain — test set)

Key questions answered:
  - Are CelebDF fakes close to or far from training fakes?
  - Does the real-video distribution shift between domains?
  - Which physics pillars show the most domain gap?

Output: results/celebdf_tsne/
"""

import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precompute_features_v2 import extract_features_from_video, aggregate_video_features

# ─── CONFIG ──────────────────────────────────────────────────────────────────

PKL_PATH       = "data/precomputed_features.pkl"
CELEBDF_REAL   = "data/celebdf/real"
CELEBDF_FAKE   = "data/celebdf/fake"
RESULTS_DIR    = "results/celebdf_tsne"
os.makedirs(RESULTS_DIR, exist_ok=True)

N_TRAIN_EACH   = 500    # samples per class from training PKL
N_CELEBDF_EACH = 300    # videos to process from Celeb-DF v2
N_FRAMES       = 8      # frames per video for feature extraction
PERPLEXITY     = 30
MAX_ITER       = 1000
RANDOM_STATE   = 42

PILLAR_NAMES = [
    "P1_vmr", "P1_res_std", "P1_hf_ratio",
    "P2_prnu_energy", "P2_face_periph",
    "P3_rg_corr", "P3_bg_corr",
    "P4_face_bg_diff", "P4_specular", "P4_shadow",
    "P5_spec_drift", "P5_spec_std",
    "P6_benford", "P6_block_art", "P6_dbl_compress",
    "P7_residual", "P7_spatial_var",
    "P8_blur_mag", "P8_dir_consist",
    "P9_flow_mag", "P9_boundary",
    "P10_rg_shift", "P10_bg_shift", "P10_edge_center",
]

COLORS = {
    'train_real':  '#2196F3',   # blue
    'train_fake':  '#F44336',   # red
    'celebdf_real':'#4CAF50',   # green
    'celebdf_fake':'#FF9800',   # orange
}

LABELS = {
    'train_real':   'Train Real (FF++/CelebVHQ)',
    'train_fake':   'Train Fake (FF++)',
    'celebdf_real': 'CelebDF-v2 Real (unseen)',
    'celebdf_fake': 'CelebDF-v2 Fake (unseen)',
}


# ─── STEP 1: LOAD TRAINING PKL & AGGREGATE PER VIDEO ─────────────────────────

def load_train_features(pkl_path, n_each):
    print(f"\n[1/4] Loading training PKL: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    features = data['features'].astype(np.float32)
    labels   = np.array(data['labels'], dtype=int)
    video_ids = data.get('video_ids', [f'v{i}' for i in range(len(labels))])

    print(f"  Loaded {len(labels)} frame-level samples")

    # Group frames by video_id and aggregate
    vid_to_frames = defaultdict(list)
    vid_to_label  = {}
    for i, (vid, lbl) in enumerate(zip(video_ids, labels)):
        vid_to_frames[vid].append(features[i])
        vid_to_label[vid] = lbl

    print(f"  Found {len(vid_to_frames)} unique videos")

    # Aggregate per video
    agg_features = []
    agg_labels   = []
    for vid, frames in vid_to_frames.items():
        agg = aggregate_video_features(frames)
        if agg is not None:
            agg_features.append(agg)
            agg_labels.append(vid_to_label[vid])

    agg_features = np.stack(agg_features)
    agg_labels   = np.array(agg_labels)

    print(f"  Aggregated to {len(agg_labels)} video-level vectors, shape={agg_features.shape}")

    # Subsample equally
    np.random.seed(RANDOM_STATE)
    real_idx = np.where(agg_labels == 0)[0]
    fake_idx = np.where(agg_labels == 1)[0]

    n_real = min(n_each, len(real_idx))
    n_fake = min(n_each, len(fake_idx))

    real_sel = np.random.choice(real_idx, n_real, replace=False)
    fake_sel = np.random.choice(fake_idx, n_fake, replace=False)

    X_real = agg_features[real_sel]
    X_fake = agg_features[fake_sel]

    print(f"  Sampled: {n_real} train-real | {n_fake} train-fake")
    return X_real, X_fake


# ─── STEP 2: EXTRACT CELEB-DF V2 FEATURES ────────────────────────────────────

def extract_celebdf_features(folder, label_name, n_videos):
    print(f"\n[{'2' if label_name=='real' else '3'}/4] Extracting CelebDF-{label_name} features...")
    if not os.path.exists(folder):
        print(f"  WARNING: folder not found: {folder}")
        return np.empty((0, 72), dtype=np.float32)

    video_files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    ])[:n_videos]

    print(f"  Found {len(video_files)} videos, processing up to {n_videos}")

    agg_features = []
    failed = 0

    for i, vf in enumerate(video_files):
        path = os.path.join(folder, vf)
        try:
            frame_feats = extract_features_from_video(path, n_frames=N_FRAMES)
            if len(frame_feats) == 0:
                failed += 1
                continue
            agg = aggregate_video_features(frame_feats)
            if agg is not None:
                agg_features.append(agg)
        except Exception as e:
            failed += 1
            continue

        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(video_files)} | ok={len(agg_features)} failed={failed}")

    print(f"  Done: {len(agg_features)} extracted | {failed} failed")
    return np.stack(agg_features) if agg_features else np.empty((0, 72), dtype=np.float32)


# ─── STEP 3: T-SNE ANALYSIS ──────────────────────────────────────────────────

def run_tsne_analysis(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake):
    print("\n[4/4] Running t-SNE analysis...")

    # Use only the mean part (first 24 dims) for t-SNE — interpretable
    # Full 72-dim is too high for t-SNE; first 24 dims = mean features (same space as trained model)
    F = 24
    Xtr_r = X_train_real[:, :F]
    Xtr_f = X_train_fake[:, :F]
    Xcd_r = X_cdf_real[:, :F]
    Xcd_f = X_cdf_fake[:, :F]

    X_all    = np.vstack([Xtr_r, Xtr_f, Xcd_r, Xcd_f])
    n_tr_r   = len(Xtr_r)
    n_tr_f   = len(Xtr_f)
    n_cd_r   = len(Xcd_r)
    n_cd_f   = len(Xcd_f)
    n_total  = len(X_all)

    group_ids = (
        ['train_real']   * n_tr_r +
        ['train_fake']   * n_tr_f +
        ['celebdf_real'] * n_cd_r +
        ['celebdf_fake'] * n_cd_f
    )

    print(f"  Total samples: {n_total}")
    print(f"    train_real={n_tr_r} | train_fake={n_tr_f} | cdf_real={n_cd_r} | cdf_fake={n_cd_f}")

    # Normalize
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    # PCA pre-reduction
    n_pca = min(12, X_scaled.shape[1], X_scaled.shape[0] - 1)
    print(f"  PCA pre-reduction to {n_pca} dims...")
    pca = PCA(n_components=n_pca, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    var_explained = pca.explained_variance_ratio_.sum()
    print(f"  PCA variance explained: {var_explained:.1%}")

    # t-SNE
    print(f"  Running t-SNE (perplexity={PERPLEXITY}, max_iter={MAX_ITER})...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(PERPLEXITY, n_total // 4),
        learning_rate=200,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    X_tsne = tsne.fit_transform(X_pca)
    print("  t-SNE complete.")

    return X_tsne, X_scaled, group_ids, scaler, (n_tr_r, n_tr_f, n_cd_r, n_cd_f)


# ─── STEP 4: PLOTS ───────────────────────────────────────────────────────────

def plot_tsne_main(X_tsne, group_ids, counts):
    n_tr_r, n_tr_f, n_cd_r, n_cd_f = counts
    groups = ['train_real', 'train_fake', 'celebdf_real', 'celebdf_fake']
    sizes  = [n_tr_r, n_tr_f, n_cd_r, n_cd_f]

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_facecolor('#F8F8F8')

    idx = 0
    for grp, sz in zip(groups, sizes):
        X_g = X_tsne[idx:idx+sz]
        ax.scatter(
            X_g[:, 0], X_g[:, 1],
            c=COLORS[grp], alpha=0.5, s=18,
            label=f"{LABELS[grp]} (n={sz})",
            edgecolors='none'
        )
        # Mark centroid
        cx, cy = X_g[:, 0].mean(), X_g[:, 1].mean()
        ax.scatter(cx, cy, c=COLORS[grp], s=200, marker='*',
                   edgecolors='black', linewidths=0.8, zorder=5)
        ax.annotate(grp.replace('_', '\n'), (cx, cy),
                    textcoords='offset points', xytext=(8, 4),
                    fontsize=8, fontweight='bold', color=COLORS[grp])
        idx += sz

    ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
    ax.set_title(
        'Phantom Lens — Domain Distribution Analysis\n'
        't-SNE: Training vs Celeb-DF v2 (Real & Fake)\n'
        '24-dim Physics Feature Space | ★ = cluster centroid',
        fontsize=13, fontweight='bold'
    )
    ax.legend(fontsize=10, markerscale=2, loc='best',
              framealpha=0.9, edgecolor='grey')
    ax.grid(True, alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'tsne_celebdf_4class.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def plot_tsne_domain_only(X_tsne, group_ids, counts):
    """Highlight domain gap: training vs celebdf, ignoring real/fake label."""
    n_tr_r, n_tr_f, n_cd_r, n_cd_f = counts
    n_train = n_tr_r + n_tr_f
    n_cdf   = n_cd_r + n_cd_f

    X_train  = X_tsne[:n_train]
    X_celebdf = X_tsne[n_train:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor('#F8F8F8')

    ax.scatter(X_train[:, 0],   X_train[:, 1],   c='#3F51B5', alpha=0.35, s=14,
               label=f'Training Distribution (n={n_train})', edgecolors='none')
    ax.scatter(X_celebdf[:, 0], X_celebdf[:, 1], c='#E91E63', alpha=0.45, s=14,
               label=f'Celeb-DF v2 (n={n_cdf})', edgecolors='none')

    # Centroids
    for X_g, color, name in [(X_train, '#3F51B5', 'Train'), (X_celebdf, '#E91E63', 'CelebDF')]:
        cx, cy = X_g[:, 0].mean(), X_g[:, 1].mean()
        ax.scatter(cx, cy, c=color, s=250, marker='*',
                   edgecolors='black', linewidths=1.0, zorder=5)
        ax.annotate(name, (cx, cy), textcoords='offset points',
                    xytext=(6, 4), fontsize=10, fontweight='bold', color=color)

    ax.set_xlabel('t-SNE Dimension 1', fontsize=13)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=13)
    ax.set_title(
        'Domain Gap Visualisation\nTraining Distribution vs Celeb-DF v2',
        fontsize=13, fontweight='bold'
    )
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'tsne_domain_gap.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def plot_feature_distributions(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake):
    """Per-pillar box plots comparing the 4 groups — only mean features (first 24 dims)."""
    F = 24
    data_groups = {
        'train_real':   X_train_real[:, :F],
        'train_fake':   X_train_fake[:, :F],
        'celebdf_real': X_cdf_real[:, :F],
        'celebdf_fake': X_cdf_fake[:, :F],
    }

    groups  = list(data_groups.keys())
    n_cols  = 6
    n_rows  = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 14))
    axes = axes.flatten()

    for dim in range(F):
        ax = axes[dim]
        vals   = [data_groups[g][:, dim] for g in groups]
        bp = ax.boxplot(vals, patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', linewidth=1.5))
        for patch, grp in zip(bp['boxes'], groups):
            patch.set_facecolor(COLORS[grp])
            patch.set_alpha(0.7)

        ax.set_title(PILLAR_NAMES[dim], fontsize=8, fontweight='bold')
        ax.set_xticks([])
        ax.grid(True, alpha=0.2, axis='y')
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for i in range(F, len(axes)):
        axes[i].set_visible(False)

    # Legend
    handles = [mpatches.Patch(color=COLORS[g], alpha=0.7, label=LABELS[g]) for g in groups]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        'Per-Feature Distribution: Training vs Celeb-DF v2\n'
        '(box = IQR, line = median, outliers hidden)',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = os.path.join(RESULTS_DIR, 'feature_distribution_boxplot.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def plot_mean_heatmap(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake):
    """Heatmap of mean feature value per group — shows which pillars shift."""
    F = 24
    data = np.stack([
        X_train_real[:, :F].mean(axis=0),
        X_train_fake[:, :F].mean(axis=0),
        X_cdf_real[:, :F].mean(axis=0),
        X_cdf_fake[:, :F].mean(axis=0),
    ])

    # Normalize each feature across groups for visual clarity
    col_min = data.min(axis=0, keepdims=True)
    col_max = data.max(axis=0, keepdims=True)
    data_norm = (data - col_min) / (col_max - col_min + 1e-8)

    fig, ax = plt.subplots(figsize=(20, 4))
    im = ax.imshow(data_norm, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)

    ax.set_yticks(range(4))
    ax.set_yticklabels([
        'Train-Real', 'Train-Fake', 'CelebDF-Real', 'CelebDF-Fake'
    ], fontsize=11)
    ax.set_xticks(range(F))
    ax.set_xticklabels(PILLAR_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_title(
        'Mean Feature Value per Group (column-normalised)\n'
        'Green = high, Red = low — diverging columns = discriminative features',
        fontsize=12, fontweight='bold'
    )
    plt.colorbar(im, ax=ax, orientation='vertical', fraction=0.01, pad=0.01)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'feature_mean_heatmap.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


def plot_std_heatmap(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake):
    """Heatmap of temporal std (dims 24-47) — shows where deepfake inconsistency is."""
    F = 24
    # std features are dims 24:48
    has_std = X_train_real.shape[1] >= 2 * F

    if not has_std:
        print("  Skipping std heatmap — aggregated features not available")
        return

    data = np.stack([
        X_train_real[:, F:2*F].mean(axis=0),
        X_train_fake[:, F:2*F].mean(axis=0),
        X_cdf_real[:, F:2*F].mean(axis=0),
        X_cdf_fake[:, F:2*F].mean(axis=0),
    ])

    col_min = data.min(axis=0, keepdims=True)
    col_max = data.max(axis=0, keepdims=True)
    data_norm = (data - col_min) / (col_max - col_min + 1e-8)

    fig, ax = plt.subplots(figsize=(20, 4))
    im = ax.imshow(data_norm, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)

    ax.set_yticks(range(4))
    ax.set_yticklabels([
        'Train-Real', 'Train-Fake', 'CelebDF-Real', 'CelebDF-Fake'
    ], fontsize=11)
    ax.set_xticks(range(F))
    ax.set_xticklabels(PILLAR_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_title(
        'Mean Temporal Std per Feature per Group (column-normalised)\n'
        'Higher = more frame-to-frame inconsistency — expected to be higher for fakes',
        fontsize=12, fontweight='bold'
    )
    plt.colorbar(im, ax=ax, orientation='vertical', fraction=0.01, pad=0.01)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'temporal_std_heatmap.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ─── STEP 5: TEXT REPORT ─────────────────────────────────────────────────────

def generate_report(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake,
                    X_tsne, counts, pca_var):
    n_tr_r, n_tr_f, n_cd_r, n_cd_f = counts
    F = 24

    # Centroids in t-SNE space
    n_tr = n_tr_r + n_tr_f
    c_tr_r  = X_tsne[:n_tr_r].mean(axis=0)
    c_tr_f  = X_tsne[n_tr_r:n_tr].mean(axis=0)
    c_cd_r  = X_tsne[n_tr:n_tr+n_cd_r].mean(axis=0)
    c_cd_f  = X_tsne[n_tr+n_cd_r:].mean(axis=0)

    def dist(a, b):
        return float(np.linalg.norm(a - b))

    # Per-feature mean comparison
    mean_tr_r  = X_train_real[:, :F].mean(axis=0)
    mean_tr_f  = X_train_fake[:, :F].mean(axis=0)
    mean_cd_r  = X_cdf_real[:, :F].mean(axis=0)
    mean_cd_f  = X_cdf_fake[:, :F].mean(axis=0)

    # Domain shift per feature: |mean_cd - mean_tr| for real videos
    real_domain_shift = np.abs(mean_cd_r - mean_tr_r)
    fake_domain_shift = np.abs(mean_cd_f - mean_tr_f)

    # Top shifted features
    top_real_shift_idx = np.argsort(real_domain_shift)[::-1][:5]
    top_fake_shift_idx = np.argsort(fake_domain_shift)[::-1][:5]

    # Temporal std comparison (dims 24:48)
    has_std = X_train_real.shape[1] >= 2 * F
    if has_std:
        std_tr_r = X_train_real[:, F:2*F].mean(axis=0)
        std_tr_f = X_train_fake[:, F:2*F].mean(axis=0)
        std_cd_r = X_cdf_real[:, F:2*F].mean(axis=0)
        std_cd_f = X_cdf_fake[:, F:2*F].mean(axis=0)

    lines = []
    lines.append("=" * 70)
    lines.append("PHANTOM LENS — CELEB-DF V2 DISTRIBUTION ANALYSIS REPORT")
    lines.append("=" * 70)
    lines.append(f"Author  : Miheer Satish Kulkarni | IIIT Nagpur | 2026")
    lines.append(f"Feature : 24-dim physics features (V2 pipeline)")
    lines.append(f"t-SNE   : perplexity={PERPLEXITY}, max_iter={MAX_ITER}")
    lines.append("")

    lines.append("─" * 70)
    lines.append("SAMPLE COUNTS")
    lines.append("─" * 70)
    lines.append(f"  Training Real  (FF++/CelebVHQ)  : {n_tr_r} video-level samples")
    lines.append(f"  Training Fake  (FF++)            : {n_tr_f} video-level samples")
    lines.append(f"  Celeb-DF v2 Real (unseen)        : {n_cd_r} video-level samples")
    lines.append(f"  Celeb-DF v2 Fake (unseen)        : {n_cd_f} video-level samples")
    lines.append(f"  Total                            : {n_tr_r+n_tr_f+n_cd_r+n_cd_f}")
    lines.append(f"  PCA variance explained           : {pca_var:.1%}")
    lines.append("")

    lines.append("─" * 70)
    lines.append("T-SNE CENTROID DISTANCES (cluster separation)")
    lines.append("─" * 70)
    lines.append(f"  Train-Real  ↔ Train-Fake    : {dist(c_tr_r, c_tr_f):.2f}  (in-domain real vs fake)")
    lines.append(f"  Train-Real  ↔ CelebDF-Real  : {dist(c_tr_r, c_cd_r):.2f}  (domain shift — real videos)")
    lines.append(f"  Train-Fake  ↔ CelebDF-Fake  : {dist(c_tr_f, c_cd_f):.2f}  (domain shift — fake videos)")
    lines.append(f"  CelebDF-Real ↔ CelebDF-Fake : {dist(c_cd_r, c_cd_f):.2f}  (within CelebDF separation)")
    lines.append(f"  Train-Real  ↔ CelebDF-Fake  : {dist(c_tr_r, c_cd_f):.2f}  (cross-domain confusion zone)")
    lines.append("")

    lines.append("─" * 70)
    lines.append("INTERPRETATION")
    lines.append("─" * 70)
    tr_ff_sep = dist(c_tr_r, c_tr_f)
    cd_sep    = dist(c_cd_r, c_cd_f)
    dom_shift_r = dist(c_tr_r, c_cd_r)
    dom_shift_f = dist(c_tr_f, c_cd_f)

    if dom_shift_f > tr_ff_sep:
        lines.append("  ⚠ CelebDF-Fake is MORE distant from Train-Fake than Train-Real")
        lines.append("    is from Train-Fake. This explains the AUC collapse on cross-")
        lines.append("    dataset evaluation — the model learned FF++ fake signatures")
        lines.append("    that do not transfer to CelebDF-v2 fakes.")
    else:
        lines.append("  CelebDF-Fake and Train-Fake are relatively close in feature space.")
        lines.append("  The cross-dataset failure may be due to scaler mismatch or")
        lines.append("  boundary features rather than fundamental distributional shift.")

    if dom_shift_r > tr_ff_sep * 0.5:
        lines.append("")
        lines.append("  ⚠ Real video domain shift is also significant. The feature")
        lines.append("    distributions of CelebDF-v2 real videos differ from training")
        lines.append("    real videos, suggesting the scaler (fitted on FF++) is")
        lines.append("    mis-normalizing the test features.")
    lines.append("")

    lines.append("─" * 70)
    lines.append("TOP 5 FEATURES WITH LARGEST DOMAIN SHIFT (real videos)")
    lines.append("  i.e. features that look different between FF++ real and CelebDF real")
    lines.append("─" * 70)
    for rank, idx in enumerate(top_real_shift_idx, 1):
        lines.append(
            f"  {rank}. {PILLAR_NAMES[idx]:<22} "
            f"train_real={mean_tr_r[idx]:+.4f}  celebdf_real={mean_cd_r[idx]:+.4f}  "
            f"shift={real_domain_shift[idx]:.4f}"
        )
    lines.append("")

    lines.append("─" * 70)
    lines.append("TOP 5 FEATURES WITH LARGEST DOMAIN SHIFT (fake videos)")
    lines.append("  i.e. features that look different between FF++ fake and CelebDF fake")
    lines.append("─" * 70)
    for rank, idx in enumerate(top_fake_shift_idx, 1):
        lines.append(
            f"  {rank}. {PILLAR_NAMES[idx]:<22} "
            f"train_fake={mean_tr_f[idx]:+.4f}  celebdf_fake={mean_cd_f[idx]:+.4f}  "
            f"shift={fake_domain_shift[idx]:.4f}"
        )
    lines.append("")

    if has_std:
        lines.append("─" * 70)
        lines.append("TEMPORAL INCONSISTENCY (std across frames per video)")
        lines.append("  Higher std = more frame-to-frame fluctuation")
        lines.append("─" * 70)
        overall_std = {
            'Train-Real':   std_tr_r.mean(),
            'Train-Fake':   std_tr_f.mean(),
            'CelebDF-Real': std_cd_r.mean(),
            'CelebDF-Fake': std_cd_f.mean(),
        }
        for name, val in overall_std.items():
            lines.append(f"  {name:<20}: mean temporal std = {val:.4f}")

        lines.append("")
        lines.append("  Top 5 features with highest temporal std in CelebDF-Fake:")
        top_std_idx = np.argsort(std_cd_f)[::-1][:5]
        for rank, idx in enumerate(top_std_idx, 1):
            lines.append(
                f"  {rank}. {PILLAR_NAMES[idx]:<22} "
                f"cdf_fake_std={std_cd_f[idx]:.4f}  "
                f"train_fake_std={std_tr_f[idx]:.4f}"
            )
        lines.append("")

    lines.append("─" * 70)
    lines.append("PER-FEATURE MEAN SUMMARY (all 24 dimensions)")
    lines.append("─" * 70)
    lines.append(f"  {'Feature':<22} {'Tr-Real':>9} {'Tr-Fake':>9} {'CD-Real':>9} {'CD-Fake':>9}")
    lines.append("  " + "-" * 60)
    for i, name in enumerate(PILLAR_NAMES):
        lines.append(
            f"  {name:<22} {mean_tr_r[i]:>+9.4f} {mean_tr_f[i]:>+9.4f} "
            f"{mean_cd_r[i]:>+9.4f} {mean_cd_f[i]:>+9.4f}"
        )
    lines.append("")

    lines.append("─" * 70)
    lines.append("OUTPUT FILES")
    lines.append("─" * 70)
    lines.append(f"  results/celebdf_tsne/tsne_celebdf_4class.png    — 4-group t-SNE")
    lines.append(f"  results/celebdf_tsne/tsne_domain_gap.png         — training vs celebdf")
    lines.append(f"  results/celebdf_tsne/feature_distribution_boxplot.png")
    lines.append(f"  results/celebdf_tsne/feature_mean_heatmap.png")
    lines.append(f"  results/celebdf_tsne/temporal_std_heatmap.png")
    lines.append(f"  results/celebdf_tsne/celebdf_distribution_report.txt")
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    print("\n" + report_text)

    report_path = os.path.join(RESULTS_DIR, 'celebdf_distribution_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f"\n  Report saved: {report_path}")

    return pca_var


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Phantom Lens — Celeb-DF v2 Distribution Analysis")
    print("  Author: Miheer Satish Kulkarni | IIIT Nagpur")
    print("=" * 70)

    # Load training data
    X_train_real, X_train_fake = load_train_features(PKL_PATH, N_TRAIN_EACH)

    # Extract CelebDF features
    X_cdf_real = extract_celebdf_features(CELEBDF_REAL, 'real', N_CELEBDF_EACH)
    X_cdf_fake = extract_celebdf_features(CELEBDF_FAKE, 'fake', N_CELEBDF_EACH)

    if len(X_cdf_real) == 0 or len(X_cdf_fake) == 0:
        print("ERROR: Could not extract CelebDF features. Check folder paths.")
        sys.exit(1)

    print(f"\nAggregated feature shapes:")
    print(f"  Train-Real   : {X_train_real.shape}")
    print(f"  Train-Fake   : {X_train_fake.shape}")
    print(f"  CelebDF-Real : {X_cdf_real.shape}")
    print(f"  CelebDF-Fake : {X_cdf_fake.shape}")

    # t-SNE
    X_tsne, X_scaled, group_ids, scaler, counts = run_tsne_analysis(
        X_train_real, X_train_fake, X_cdf_real, X_cdf_fake
    )

    # PCA variance (recompute for report)
    F = 24
    X_all_mean = np.vstack([
        X_train_real[:, :F], X_train_fake[:, :F],
        X_cdf_real[:, :F],   X_cdf_fake[:, :F]
    ])
    scaler2 = StandardScaler()
    X_sc2 = scaler2.fit_transform(X_all_mean)
    n_pca = min(12, X_sc2.shape[1], X_sc2.shape[0] - 1)
    pca2 = PCA(n_components=n_pca, random_state=RANDOM_STATE)
    pca2.fit(X_sc2)
    pca_var = pca2.explained_variance_ratio_.sum()

    print("\nGenerating plots...")
    plot_tsne_main(X_tsne, group_ids, counts)
    plot_tsne_domain_only(X_tsne, group_ids, counts)
    plot_feature_distributions(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake)
    plot_mean_heatmap(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake)
    plot_std_heatmap(X_train_real, X_train_fake, X_cdf_real, X_cdf_fake)

    generate_report(
        X_train_real, X_train_fake, X_cdf_real, X_cdf_fake,
        X_tsne, counts, pca_var
    )

    print("\n" + "=" * 70)
    print("  Analysis complete. All files saved to results/celebdf_tsne/")
    print("=" * 70)


if __name__ == "__main__":
    main()
