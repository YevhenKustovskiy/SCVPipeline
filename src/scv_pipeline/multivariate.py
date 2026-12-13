from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

DEFAULT_PHENOTYPE_FEATURES: list[str] = [
    "area_px",
    "perimeter_px",
    "equiv_diameter_px",
    "extent",
    "circularity",
    "solidity",
    "convexity",
    "feret_aspect",
    "ellipse_aspect_ratio",
    "eccentricity",
    "radius_cv",
    "dist_to_dish_center_px",
    "norm_dist_to_dish_center",
    "nn_dist_px",
    "neighbors_in_radius",
    "col_lab_l_mean",
    "col_lab_a_mean",
    "col_lab_b_mean",
    "col_hsv_s_mean",
    "col_hsv_v_mean",
    "delta_median_lab_l",
    "delta_median_lab_a",
    "delta_median_lab_b",
    "core_minus_rim_gray",
]

DEFAULT_CFA_MODEL_SPEC = """
SizeVigor =~ area_px + perimeter_px + feret_aspect + ellipse_aspect_ratio
BoundaryShape =~ circularity + solidity + convexity + radius_cv
OpticalPigment =~ col_lab_l_mean + col_lab_a_mean + col_lab_b_mean + core_minus_rim_gray
PlateContext =~ norm_dist_to_dish_center + nn_dist_px + neighbors_in_radius
"""


@dataclass
class MultivariateConfig:
    features: list[str] = field(default_factory=lambda: list(DEFAULT_PHENOTYPE_FEATURES))
    require_mask_geometry: bool = True
    class_filter: str | None = None
    n_pca_components: int = 5
    tsne_perplexity: float = 30.0
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    n_factors: int = 4
    efa_rotation: str = "promax"  # "promax" | "oblimin" | "varimax"
    cfa_model_spec: str = DEFAULT_CFA_MODEL_SPEC
    random_state: int = 42


@dataclass
class MultivariateResult:
    table_with_embeddings: pd.DataFrame
    pca_loadings: pd.DataFrame
    pca_explained_variance: pd.DataFrame
    kmo_per_feature: pd.Series | None
    kmo_overall: float | None
    bartlett_stat: float | None
    bartlett_p_value: float | None
    efa_loadings: pd.DataFrame | None
    efa_communalities: pd.Series | None
    cfa_estimates: pd.DataFrame | None
    cfa_fit_stats: pd.DataFrame | None


def _prepare_numeric_matrix(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    available = [c for c in features if c in df.columns]
    if not available:
        raise ValueError("None of the requested phenotyping features exist in the DataFrame.")

    num_df = df[available].apply(pd.to_numeric, errors="coerce")
    # Drop columns that are all-NaN or have zero variance
    valid_cols = [
        c for c in num_df.columns
        if num_df[c].notna().sum() >= 2 and float(num_df[c].std(skipna=True)) > 1e-12
    ]
    if len(valid_cols) < 2:
        raise ValueError("Fewer than 2 non-constant numeric features available for multivariate analysis.")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    imputed = imputer.fit_transform(num_df[valid_cols])
    scaled = scaler.fit_transform(imputed)
    scaled_df = pd.DataFrame(scaled, columns=valid_cols, index=df.index)
    return scaled_df, scaled, valid_cols


def run_dimensionality_reduction(
    scaled: np.ndarray,
    feature_names: list[str],
    config: MultivariateConfig,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    n_samples, n_feats = scaled.shape
    embeddings: dict[str, np.ndarray] = {}

    # 1. PCA
    n_pca = max(1, min(config.n_pca_components, n_samples, n_feats))
    pca = PCA(n_components=n_pca, random_state=config.random_state)
    pca_scores = pca.fit_transform(scaled)
    for i in range(pca_scores.shape[1]):
        embeddings[f"pca_{i + 1}"] = pca_scores[:, i]

    pc_cols = [f"PC{i + 1}" for i in range(n_pca)]
    pca_loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=pc_cols,
    )
    pca_evr = pd.DataFrame({
        "component": pc_cols,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        "eigenvalue": pca.explained_variance_,
    })

    # 2. t-SNE (requires at least 2 samples)
    if n_samples >= 3:
        eff_perp = min(config.tsne_perplexity, float(max(2, (n_samples - 1) // 3)))
        tsne = TSNE(
            n_components=2,
            perplexity=eff_perp,
            random_state=config.random_state,
            init="pca",
            learning_rate="auto",
        )
        tsne_coords = tsne.fit_transform(scaled)
        embeddings["tsne_1"] = tsne_coords[:, 0]
        embeddings["tsne_2"] = tsne_coords[:, 1]

    # 3. UMAP (optional dependency: umap-learn)
    if n_samples >= 4:
        try:
            import umap  # type: ignore[import-not-found]

            eff_neighbors = max(2, min(config.umap_n_neighbors, n_samples - 1))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=eff_neighbors,
                min_dist=config.umap_min_dist,
                random_state=config.random_state,
            )
            umap_coords = reducer.fit_transform(scaled)
            embeddings["umap_1"] = umap_coords[:, 0]
            embeddings["umap_2"] = umap_coords[:, 1]
        except ImportError:
            pass

    return embeddings, pca_loadings, pca_evr


def run_efa(
    scaled_df: pd.DataFrame,
    config: MultivariateConfig,
) -> tuple[
    pd.Series | None,
    float | None,
    float | None,
    float | None,
    pd.DataFrame | None,
    pd.Series | None,
]:
    """Run KMO, Bartlett test, and Exploratory Factor Analysis if factor_analyzer is installed."""
    try:
        from factor_analyzer import FactorAnalyzer
        from factor_analyzer.factor_analyzer import (
            calculate_bartlett_sphericity,
            calculate_kmo,
        )
    except ImportError:
        return None, None, None, None, None, None

    n_samples, n_vars = scaled_df.shape
    if n_samples <= n_vars or n_vars < 3:
        return None, None, None, None, None, None

    kmo_per_var, kmo_model = calculate_kmo(scaled_df)
    bart_stat, bart_p = calculate_bartlett_sphericity(scaled_df)

    n_factors = max(1, min(config.n_factors, n_vars - 1))
    fa = FactorAnalyzer(
        n_factors=n_factors,
        rotation=config.efa_rotation,  # type: ignore[arg-type]
        method="minres",
    )
    fa.fit(scaled_df)

    factor_cols = [f"Factor{i + 1}" for i in range(n_factors)]
    loadings_df = pd.DataFrame(fa.loadings_, index=scaled_df.columns, columns=factor_cols)
    communalities = pd.Series(fa.get_communalities(), index=scaled_df.columns, name="communality")

    return (
        pd.Series(kmo_per_var, index=scaled_df.columns, name="kmo"),
        float(kmo_model),
        float(bart_stat),
        float(bart_p),
        loadings_df,
        communalities,
    )


def run_cfa(
    df_numeric: pd.DataFrame,
    model_spec: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Run Confirmatory Factor Analysis via semopy if installed."""
    try:
        import semopy  # type: ignore[import-not-found]
    except ImportError:
        return None, None

    # Keep only variables referenced in model_spec that exist in df_numeric
    referenced_cols = [
        col for col in df_numeric.columns
        if col in model_spec
    ]
    if len(referenced_cols) < 3:
        return None, None

    cfa_df = df_numeric[referenced_cols].dropna()
    if len(cfa_df) < 10:
        return None, None

    model = semopy.Model(model_spec)
    model.fit(cfa_df)
    estimates = model.inspect()
    fit_stats = semopy.calc_stats(model)
    return estimates, fit_stats


def analyze_phenotypes_multivariate(
    df: pd.DataFrame,
    config: MultivariateConfig | None = None,
    out_dir: Path | str | None = None,
) -> MultivariateResult:
    cfg = config or MultivariateConfig()
    work_df = df.copy()

    if "source_model" in work_df.columns:
        work_df = work_df[work_df["source_model"] != "petri_dish"].copy()
    if cfg.class_filter and "class_name" in work_df.columns:
        work_df = work_df[work_df["class_name"] == cfg.class_filter].copy()
    if cfg.require_mask_geometry and "has_mask_geometry" in work_df.columns:
        masked_df = work_df[work_df["has_mask_geometry"] == True]  # noqa: E712
        if not masked_df.empty:
            work_df = masked_df.copy()

    scaled_df, scaled, valid_cols = _prepare_numeric_matrix(work_df, cfg.features)
    embeddings, pca_loadings, pca_evr = run_dimensionality_reduction(scaled, valid_cols, cfg)

    for col_name, arr in embeddings.items():
        work_df[col_name] = arr

    kmo_series, kmo_overall, bart_stat, bart_p, efa_loadings, efa_comm = run_efa(scaled_df, cfg)
    cfa_estimates, cfa_fit_stats = run_cfa(
        work_df[valid_cols].apply(pd.to_numeric, errors="coerce"),
        cfg.cfa_model_spec,
    )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        work_df.to_csv(out_path / "phenotypes_embeddings.csv", index=False)
        pca_loadings.to_csv(out_path / "pca_loadings.csv")
        pca_evr.to_csv(out_path / "pca_explained_variance.csv", index=False)
        if efa_loadings is not None:
            efa_loadings.to_csv(out_path / "efa_loadings.csv")
        if efa_comm is not None:
            efa_comm.to_csv(out_path / "efa_communalities.csv")
        if cfa_estimates is not None:
            cfa_estimates.to_csv(out_path / "cfa_estimates.csv", index=False)
        if cfa_fit_stats is not None:
            cfa_fit_stats.to_csv(out_path / "cfa_fit_stats.csv")

    return MultivariateResult(
        table_with_embeddings=work_df,
        pca_loadings=pca_loadings,
        pca_explained_variance=pca_evr,
        kmo_per_feature=kmo_series,
        kmo_overall=kmo_overall,
        bartlett_stat=bart_stat,
        bartlett_p_value=bart_p,
        efa_loadings=efa_loadings,
        efa_communalities=efa_comm,
        cfa_estimates=cfa_estimates,
        cfa_fit_stats=cfa_fit_stats,
    )
