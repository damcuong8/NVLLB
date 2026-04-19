"""
Speaker Clustering Pipeline
- Trích xuất embedding từ audio file dùng pyannote WeSpeaker ResNet34
- Lưu embedding: ``<ID>.npy`` hoặc ``--sequential-npy`` → ``000001.npy`` + ``embedding_manifest.csv``
- Phân cụm: HDBSCAN CPU (hdbscan) hoặc GPU (NVIDIA cuML) — ``tune`` / ``cluster --backend``
- Hỗ trợ K-distance plot để tune epsilon
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_BAHNAR_ROOT = Path(__file__).resolve().parent
EMBEDDING_MANIFEST = "embedding_manifest.csv"
DEFAULT_EXTRACT_CSV_PATHS = sorted(
    str(p)
    for p in (
        *(_BAHNAR_ROOT.glob("final_dataset/manifest_csv/*.csv")),
        *(_BAHNAR_ROOT.glob("final_dataset/test_csv/*.csv")),
    )
)


# ─────────────────────────────────────────────
# 1. EMBEDDING EXTRACTION
# ─────────────────────────────────────────────

def _resolve_torch_device(device: str | None):
    import torch
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(hf_token: str | None = None, device: str | None = "auto"):
    """
    WeSpeaker inference. Pyannote `Inference(..., device=None)` dùng `model.device`;
    checkpoint `from_pretrained` thường nằm CPU — cần truyền device rõ (vd. cuda) để chạy GPU.
    """
    import torch
    from pyannote.audio import Model, Inference
    model = Model.from_pretrained(
        "pyannote/wespeaker-voxceleb-resnet34-LM",
        use_auth_token=hf_token,
    )
    dev = _resolve_torch_device(device)
    inference = Inference(model, window="whole", device=dev)
    logger.info(f"WeSpeaker inference device: {dev} (torch.cuda.is_available()={torch.cuda.is_available()})")
    return inference


def load_audio_for_pyannote(audio_path: Path) -> dict:
    """
    Đọc WAV/FLAC/... bằng soundfile rồi truyền dict ``waveform`` + ``sample_rate`` cho pyannote.
    Tránh ``AudioDecoder``/torchcodec (thường lỗi thiếu ``libnvrtc.so.13`` hoặc FFmpeg/torch không khớp).
    """
    import torch
    import soundfile as sf

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # (frames, ch) → (ch, frames); copy để torch.from_numpy an toàn với buffer chỉ-đọc
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    return {
        "waveform": waveform,
        "sample_rate": int(sr),
        "uri": audio_path.stem,
    }


def extract_and_save_embeddings(
    csv_paths: list[str],
    output_dir: str,
    hf_token: str | None = None,
    device: str | None = "auto",
    skip_existing: bool = False,
    batch_log_every: int = 500,
    audio_root: str | None = None,
    sequential_npy: bool = False,
):
    """
    Đọc nhiều CSV, trích xuất embedding theo Audio_path.
    Mặc định lưu ``<output_dir>/<ID>.npy``; với ``sequential_npy=True`` lưu
    ``000001.npy`` … theo thứ tự dòng và ghi ``embedding_manifest.csv``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Gom tất cả row từ các CSV
    dfs = []
    for p in csv_paths:
        df = pd.read_csv(p, usecols=["ID", "Audio_path"])
        # Không dùng tên cột bắt đầu bằng _: itertuples() bỏ qua → AttributeError
        df["csv_dir"] = str(Path(audio_root).resolve() if audio_root else Path(p).parent)
        dfs.append(df)
    all_rows = pd.concat(dfs, ignore_index=True)
    logger.info(f"Tổng số audio cần xử lý: {len(all_rows)}")
    if skip_existing:
        logger.info(
            "Bỏ qua (skip-existing): file .npy đã tồn tại thì không trích xuất lại."
        )
    if sequential_npy:
        logger.info(
            f"Chế độ sequential: lưu {output_dir}/000001.npy … + {EMBEDDING_MANIFEST} "
            "(plot/tune/cluster: truyền cùng --csv như lúc extract để khớp thứ tự dòng)."
        )

    inference = load_model(hf_token, device=device)

    skipped = 0
    errors = 0
    manifest_rows: list[dict] = []

    for i, row in enumerate(all_rows.itertuples(index=False), 1):
        if sequential_npy:
            out_path = output_dir / f"{i:06d}.npy"
        else:
            out_path = output_dir / f"{row.ID}.npy"

        def record_manifest(has_emb: bool) -> None:
            if sequential_npy:
                manifest_rows.append(
                    {"row_idx": i, "ID": row.ID, "has_emb": int(has_emb)}
                )

        if skip_existing and out_path.exists():
            skipped += 1
            record_manifest(True)
            continue

        # Resolve đường dẫn audio
        audio_path_str = str(row.Audio_path)
        if audio_root:
            clean_path = audio_path_str
            while clean_path.startswith("../"):
                clean_path = clean_path[3:]
            audio_path = Path(audio_root) / clean_path
        else:
            audio_path = Path(row.csv_dir) / audio_path_str
        if not audio_path.exists():
            logger.warning(f"[{i}] Không tìm thấy file: {audio_path}")
            errors += 1
            record_manifest(False)
            continue

        try:
            audio_file = load_audio_for_pyannote(audio_path)
            embedding = inference(audio_file)  # (1, D) numpy array
            np.save(out_path, embedding.squeeze())   # lưu (D,)
            record_manifest(True)
        except Exception as e:
            logger.warning(f"[{i}] Lỗi khi xử lý {audio_path}: {e}")
            errors += 1
            record_manifest(False)
            continue

        if i % batch_log_every == 0:
            logger.info(f"  [{i}/{len(all_rows)}] đã xử lý, bỏ qua={skipped}, lỗi={errors}")

    if sequential_npy:
        pd.DataFrame(manifest_rows).to_csv(
            output_dir / EMBEDDING_MANIFEST, index=False
        )
        logger.info(f"Đã ghi manifest: {output_dir / EMBEDDING_MANIFEST}")

    logger.info(
        f"Hoàn thành. Tổng={len(all_rows)}, bỏ qua={skipped} (đã có .npy), "
        f"lỗi={errors}, đã trích xuất mới={len(all_rows) - skipped - errors}"
    )


# ─────────────────────────────────────────────
# 2. LOAD EMBEDDINGS FROM DISK
# ─────────────────────────────────────────────

def load_embeddings(embedding_dir: str, csv_paths: list[str] | None = None):
    """
    Đọc các file .npy từ embedding_dir.
    Nếu có ``embedding_manifest.csv`` (extract với ``--sequential-npy``), load
    theo ``row_idx`` khớp thứ tự dòng CSV (cần cùng bộ ``--csv`` như lúc extract).
    Ngược lại: ``<ID>.npy``; nếu có csv_paths thì lọc theo tập ID.
    Trả về (ids, embeddings_matrix).
    """
    embedding_dir = Path(embedding_dir)
    manifest_path = embedding_dir / EMBEDDING_MANIFEST

    if manifest_path.exists():
        man = pd.read_csv(manifest_path)
        by_row = {int(r["row_idx"]): r for _, r in man.iterrows()}

        if csv_paths:
            dfs = [pd.read_csv(p, usecols=["ID"]) for p in csv_paths]
            full_ids = pd.concat(dfs, ignore_index=True)["ID"].astype(str).tolist()
            ids, vecs = [], []
            for pos, sid in enumerate(full_ids, start=1):
                if pos not in by_row:
                    continue
                r = by_row[pos]
                if int(r["has_emb"]) != 1:
                    continue
                if str(r["ID"]) != sid:
                    logger.warning(
                        f"Dòng {pos}: ID trong CSV ({sid}) khác manifest ({r['ID']}), dùng theo manifest"
                    )
                p = embedding_dir / f"{pos:06d}.npy"
                if not p.exists():
                    logger.warning(f"Thiếu file: {p}")
                    continue
                ids.append(sid)
                vecs.append(np.load(p))
        else:
            ids, vecs = [], []
            for pos in sorted(by_row.keys()):
                r = by_row[pos]
                if int(r["has_emb"]) != 1:
                    continue
                p = embedding_dir / f"{pos:06d}.npy"
                if not p.exists():
                    continue
                ids.append(str(r["ID"]))
                vecs.append(np.load(p))

        embeddings = np.stack(vecs, axis=0)
        logger.info(f"Loaded {len(ids)} embeddings (manifest), shape={embeddings.shape}")
        return ids, embeddings

    if csv_paths:
        dfs = [pd.read_csv(p, usecols=["ID"]) for p in csv_paths]
        ids_needed = set(pd.concat(dfs)["ID"].astype(str).tolist())
    else:
        ids_needed = None

    ids, vecs = [], []
    for npy_file in sorted(embedding_dir.glob("*.npy")):
        id_ = npy_file.stem
        if ids_needed and id_ not in ids_needed:
            continue
        vec = np.load(npy_file)
        ids.append(id_)
        vecs.append(vec)

    embeddings = np.stack(vecs, axis=0)
    logger.info(f"Loaded {len(ids)} embeddings, shape={embeddings.shape}")
    return ids, embeddings


# ─────────────────────────────────────────────
# 3. K-DISTANCE PLOT (tune epsilon)
# ─────────────────────────────────────────────

def plot_kdistance(
    embeddings: np.ndarray,
    k: int = 20,
    sample_size: int = 15000,
    save_path: str = "kdistance_plot.png",
):
    """
    Vẽ K-distance graph để tìm epsilon tốt cho HDBSCAN.
    Điểm "gãy" (elbow) của đường cong chính là epsilon lý tưởng.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize

    if len(embeddings) > sample_size:
        idx = np.random.choice(len(embeddings), sample_size, replace=False)
        subset = embeddings[idx]
        logger.info(f"K-distance: dùng {sample_size} mẫu ngẫu nhiên")
    else:
        subset = embeddings

    subset = normalize(subset)

    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nbrs.fit(subset)
    distances, _ = nbrs.kneighbors(subset)
    kth_distances = np.sort(distances[:, k - 1])[::-1]

    plt.figure(figsize=(10, 5))
    plt.plot(kth_distances)
    plt.xlabel("Điểm (sắp xếp theo khoảng cách giảm dần)")
    plt.ylabel(f"Khoảng cách đến láng giềng thứ {k}")
    plt.title(f"K-Distance Graph (k={k}) – tìm điểm 'gãy' để chọn epsilon")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    logger.info(f"Đã lưu K-distance plot tại: {save_path}")

    # Gợi ý nhanh
    p10 = np.percentile(kth_distances, 90)  # 10% tail
    p5  = np.percentile(kth_distances, 95)
    logger.info(f"Gợi ý epsilon: {p10:.4f} (nghiêm) – {p5:.4f} (thoải)")


# ─────────────────────────────────────────────
# 4. HDBSCAN (hdbscan CPU / cuML GPU)
# ─────────────────────────────────────────────

def resolve_cluster_backend(backend: str) -> str:
    """
    ``auto``: dùng cuML trên GPU nếu import được và có ít nhất một CUDA device;
    ngược lại ``hdbscan`` CPU.
    """
    if backend == "hdbscan":
        return "hdbscan"
    if backend == "cuml":
        try:
            import cupy as cp  # noqa: F401
            from cuml.cluster import HDBSCAN  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "backend=cuml cần cuml-cu12 + cupy. "
                "Ví dụ: pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com"
            ) from e
        return "cuml"
    if backend == "auto":
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                return "hdbscan"
            from cuml.cluster import HDBSCAN  # noqa: F401
            return "cuml"
        except Exception:
            return "hdbscan"
    raise ValueError(f"backend không hợp lệ: {backend}")


def hdbscan_fit_predict(
    embeddings: np.ndarray,
    min_cluster_size: int,
    cluster_selection_epsilon: float,
    metric: str = "euclidean",
    backend: str = "auto",
    *,
    already_normalized: bool = False,
) -> tuple[np.ndarray, str]:
    """
    L2-normalize embeddings (trừ khi ``already_normalized=True``), chạy HDBSCAN,
    trả về (labels numpy int64, tên backend đã dùng).
    """
    from sklearn.preprocessing import normalize

    X = np.asarray(embeddings)
    if not already_normalized:
        X = normalize(X)
    used = resolve_cluster_backend(backend)

    if used == "cuml":
        import cupy as cp
        from cuml.cluster import HDBSCAN

        Xg = cp.asarray(X, dtype=cp.float64)
        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            cluster_selection_epsilon=cluster_selection_epsilon,
            metric=metric,
            prediction_data=False,
        )
        labels = clusterer.fit_predict(Xg)
        return cp.asnumpy(labels), used

    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        prediction_data=True,
        core_dist_n_jobs=-1,
    )
    labels = clusterer.fit_predict(X)
    return np.asarray(labels), used


def cluster_speakers(
    embeddings: np.ndarray,
    min_cluster_size: int = 5,
    cluster_selection_epsilon: float = 0.10,
    metric: str = "euclidean",
    backend: str = "auto",
) -> np.ndarray:
    """
    Chạy HDBSCAN trên embeddings (L2-normalize bên trong).
    Trả về mảng label (−1 = noise).
    """
    logger.info(
        f"HDBSCAN (backend={backend}): min_cluster_size={min_cluster_size}, "
        f"epsilon={cluster_selection_epsilon}, metric={metric}"
    )
    labels, used = hdbscan_fit_predict(
        embeddings,
        min_cluster_size=min_cluster_size,
        cluster_selection_epsilon=cluster_selection_epsilon,
        metric=metric,
        backend=backend,
        already_normalized=False,
    )
    logger.info(f"Đã dùng backend: {used}")
    return labels


def cluster_distribution(labels: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """
    Mỗi hàng = một cụm (không gồm noise -1).
    Cột: speaker_id, n_samples, pct_of_total, pct_of_clustered.
    Trả về (df, meta) với meta: n_noise, noise_pct, n_clusters, total_points.
    """
    s = pd.Series(np.asarray(labels).ravel())
    total = len(s)
    n_noise = int((s == -1).sum())
    clustered = s[s != -1]
    n_clu = len(clustered)
    vc = clustered.value_counts().sort_index()
    df = pd.DataFrame(
        {
            "speaker_id": vc.index.astype(np.int64),
            "n_samples": vc.values.astype(np.int64),
        }
    )
    df["pct_of_total"] = (df["n_samples"] / total * 100).round(4)
    df["pct_of_clustered"] = (
        (df["n_samples"] / n_clu * 100).round(4) if n_clu else 0.0
    )
    meta = {
        "n_noise": n_noise,
        "noise_pct": (n_noise / total * 100) if total else 0.0,
        "n_clusters": len(df),
        "total_points": total,
    }
    return df, meta


def log_per_cluster_counts(labels: np.ndarray) -> None:
    """In từng cụm (theo id tăng dần) và dòng noise (-1) nếu có."""
    s = pd.Series(np.asarray(labels).ravel())
    lines: list[str] = []
    clustered_ids = sorted(int(x) for x in s[s != -1].unique())
    for cid in clustered_ids:
        cnt = int((s == cid).sum())
        lines.append(f"cụm {cid}: {cnt} mẫu")
    n_noise = int((s == -1).sum())
    if n_noise:
        lines.append(f"noise (-1): {n_noise} mẫu")
    if not lines:
        logger.info("Số mẫu theo cụm: (trống)")
        return
    logger.info("Số mẫu theo cụm:\n" + "\n".join(lines))


def evaluate_clusters(labels: np.ndarray):
    log_per_cluster_counts(labels)


# ─────────────────────────────────────────────
# 5. SAVE RESULTS
# ─────────────────────────────────────────────

def save_cluster_results(ids: list[str], labels: np.ndarray, output_csv: str):
    df = pd.DataFrame({"ID": ids, "speaker_id": labels})
    df.to_csv(output_csv, index=False)
    logger.info(f"Đã lưu kết quả phân cụm: {output_csv}")


def save_cluster_distribution(labels: np.ndarray, output_csv: str) -> None:
    df, _meta = cluster_distribution(labels)
    df.to_csv(output_csv, index=False)
    logger.info(f"Đã lưu phân bố cụm: {output_csv}")


# ─────────────────────────────────────────────
# 6. TUNE – thử nhiều giá trị epsilon
# ─────────────────────────────────────────────

def tune_epsilon(
    embeddings: np.ndarray,
    epsilon_values: list[float] | None = None,
    min_cluster_size: int = 5,
    sample_size: int | None = 20000,
    backend: str = "auto",
):
    """
    Chạy HDBSCAN với nhiều giá trị epsilon, in bảng so sánh số cụm và noise.

    ``sample_size=None``: dùng toàn bộ ``embeddings`` (chậm / tốn RAM hoặc VRAM với ~300k điểm).
    """
    from sklearn.preprocessing import normalize

    if epsilon_values is None:
        epsilon_values = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]

    n = len(embeddings)
    if sample_size is None:
        subset = normalize(np.asarray(embeddings))
        logger.warning(
            f"Tune FULL: {n} vector — mỗi epsilon là một lần HDBSCAN toàn tập; "
            "có thể rất lâu và cần nhiều RAM/VRAM."
        )
    elif n <= sample_size:
        subset = normalize(np.asarray(embeddings))
        logger.info(f"Tune: dùng full {n} mẫu (≤ --sample {sample_size})")
    else:
        idx = np.random.choice(n, sample_size, replace=False)
        subset = normalize(np.asarray(embeddings[idx]))
        logger.info(f"Tune: dùng {sample_size} mẫu ngẫu nhiên / {n}")

    used = resolve_cluster_backend(backend)
    logger.info(f"Tune backend: {used}")

    print(f"\n{'epsilon':>10} | {'n_clusters':>10} | {'noise%':>8} | {'median_size':>12}")
    print("-" * 50)
    for eps in epsilon_values:
        labels, _ = hdbscan_fit_predict(
            subset,
            min_cluster_size=min_cluster_size,
            cluster_selection_epsilon=eps,
            metric="euclidean",
            backend=backend,
            already_normalized=True,
        )
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_ratio = (labels == -1).mean() * 100
        sizes = pd.Series(labels[labels != -1]).value_counts()
        median_sz = sizes.median() if len(sizes) else 0
        print(f"{eps:>10.3f} | {n_clusters:>10} | {noise_ratio:>7.1f}% | {median_sz:>12.1f}")
    print()


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Speaker Clustering Pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    # --- extract ---
    ex = sub.add_parser("extract", help="Trích xuất embedding từ CSV và lưu .npy")
    ex.add_argument(
        "--csv",
        nargs="+",
        default=DEFAULT_EXTRACT_CSV_PATHS,
        help=(
            "Đường dẫn các file CSV "
            "(mặc định: mọi *.csv trong final_dataset/manifest_csv và final_dataset/test_csv)"
        ),
    )
    ex.add_argument(
        "--emb-dir",
        default=str(_BAHNAR_ROOT / "final_dataset/embeddings"),
        help="Thư mục lưu embedding .npy (mặc định: final_dataset/embeddings)",
    )
    ex.add_argument("--hf-token", default=None, help="HuggingFace token (nếu cần)")
    ex.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Thiết bị cho WeSpeaker: auto=cuda nếu có, không thì cpu (mặc định trước đây hay chỉ CPU)",
    )
    ex.add_argument(
        "--skip-existing",
        action="store_true",
        help="Nếu file .npy đích đã có thì bỏ qua (tiếp tục extract). Mặc định: ghi đè / trích xuất lại.",
    )
    ex.add_argument(
        "--sequential-npy",
        action="store_true",
        help=(
            "Lưu 000001.npy, 000002.npy, … theo thứ tự dòng CSV và ghi embedding_manifest.csv. "
            "plot/tune/cluster: dùng cùng --csv như extract."
        ),
    )
    ex.add_argument(
        "--audio-root",
        default=None,
        help=(
            "Thư mục gốc để resolve Audio_path trong CSV. "
            "Mặc định: thư mục chứa file CSV. "
            "Dùng khi Audio_path dùng ../ nhưng audio thực sự nằm chỗ khác. "
            "Ví dụ: --audio-root final_dataset"
        ),
    )

    # --- plot ---
    pl = sub.add_parser("plot", help="Vẽ K-distance để chọn epsilon")
    pl.add_argument("--emb-dir", required=True)
    pl.add_argument("--csv", nargs="*", default=None)
    pl.add_argument("--k", type=int, default=5)
    pl.add_argument("--sample", type=int, default=15000)
    pl.add_argument("--out", default="kdistance_plot.png")

    # --- tune ---
    tu = sub.add_parser(
        "tune",
        help="Thử nhiều epsilon (mặc định mẫu ngẫu nhiên; dùng --full cho cả tập)",
    )
    tu.add_argument(
        "--emb-dir",
        default=str(_BAHNAR_ROOT / "final_dataset/embeddings"),
        help="Thư mục chứa .npy",
    )
    tu.add_argument("--csv", nargs="*", default=None)
    tu.add_argument(
        "--sample",
        type=int,
        default=20000,
        help="Số vector ngẫu nhiên (bị bỏ qua nếu --full)",
    )
    tu.add_argument(
        "--full",
        action="store_true",
        help="HDBSCAN trên toàn bộ embedding đã load (mỗi giá trị epsilon một lần fit full)",
    )
    tu.add_argument("--min-cluster-size", type=int, default=5)
    tu.add_argument(
        "--epsilons", nargs="+", type=float,
        default=[0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25],
    )
    tu.add_argument(
        "--backend",
        choices=("auto", "hdbscan", "cuml"),
        default="auto",
        help="HDBSCAN: auto=cuML GPU nếu có, không thì hdbscan CPU",
    )

    # --- cluster ---
    cl = sub.add_parser("cluster", help="Chạy HDBSCAN và lưu kết quả")
    cl.add_argument(
        "--emb-dir",
        default=str(_BAHNAR_ROOT / "final_dataset/embeddings"),
        help="Thư mục chứa .npy",
    )
    cl.add_argument("--csv", nargs="*", default=None)
    cl.add_argument("--out-csv", default="speaker_clusters.csv")
    cl.add_argument("--min-cluster-size", type=int, default=5)
    cl.add_argument("--epsilon", type=float, default=0.10)
    cl.add_argument(
        "--backend",
        choices=("auto", "hdbscan", "cuml"),
        default="auto",
        help="HDBSCAN: auto=cuML GPU nếu có, không thì hdbscan CPU",
    )
    cl.add_argument(
        "--dist-csv",
        default=None,
        help="Lưu phân bố kích thước cụm (speaker_id, n_samples, %%): đường dẫn file CSV",
    )

    # --- dist (từ CSV đã cluster) ---
    di = sub.add_parser(
        "dist",
        help="Tính & lưu phân bố cụm từ file CSV kết quả cluster (không cần embedding)",
    )
    di.add_argument("--in-csv", required=True, help="CSV có cột speaker_id (hoặc --label-col)")
    di.add_argument("--out-csv", required=True, help="Ghi bảng phân bố cụm")
    di.add_argument(
        "--label-col",
        default="speaker_id",
        help="Tên cột nhãn cụm (mặc định speaker_id; -1 = noise)",
    )

    return p.parse_args()


def main():
    args = parse_args()

    if args.cmd == "extract":
        extract_and_save_embeddings(
            csv_paths=args.csv,
            output_dir=args.emb_dir,
            hf_token=args.hf_token,
            device=args.device,
            skip_existing=args.skip_existing,
            audio_root=args.audio_root,
            sequential_npy=args.sequential_npy,
        )

    elif args.cmd == "plot":
        ids, embeddings = load_embeddings(args.emb_dir, args.csv)
        plot_kdistance(embeddings, k=args.k, sample_size=args.sample, save_path=args.out)

    elif args.cmd == "tune":
        ids, embeddings = load_embeddings(args.emb_dir, args.csv)
        tune_epsilon(
            embeddings,
            epsilon_values=args.epsilons,
            min_cluster_size=args.min_cluster_size,
            sample_size=None if args.full else args.sample,
            backend=args.backend,
        )

    elif args.cmd == "cluster":
        ids, embeddings = load_embeddings(args.emb_dir, args.csv)
        labels = cluster_speakers(
            embeddings,
            min_cluster_size=args.min_cluster_size,
            cluster_selection_epsilon=args.epsilon,
            backend=args.backend,
        )
        evaluate_clusters(labels)
        save_cluster_results(ids, labels, args.out_csv)
        if args.dist_csv:
            save_cluster_distribution(labels, args.dist_csv)

    elif args.cmd == "dist":
        df_in = pd.read_csv(args.in_csv)
        if args.label_col not in df_in.columns:
            raise SystemExit(f"Không có cột '{args.label_col}' trong {args.in_csv}")
        labels = df_in[args.label_col].to_numpy()
        save_cluster_distribution(labels, args.out_csv)
        log_per_cluster_counts(labels)


if __name__ == "__main__":
    main()
