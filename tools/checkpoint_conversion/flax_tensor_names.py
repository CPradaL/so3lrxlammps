"""Checkpoint parameter paths and their corresponding native state keys.

Derived from the SO3Krates PyTorch port's Flax conversion table, which was
also used for the dev14 numerical reference. This module has no dependencies.
"""

def checkpoint_tensor_names(model: dict) -> dict[str, str]:
    num_layers = model["num_layers"]
    layer_norm_1 = model["layer_normalization_1"]
    layer_norm_2 = model["layer_normalization_2"]
    residual_mlp_1 = model["residual_mlp_1"]
    residual_mlp_2 = model["residual_mlp_2"]
    energy_learn_atomic_type_shifts = model["energy_learn_atomic_type_shifts"]
    energy_learn_atomic_type_scales = model["energy_learn_atomic_type_scales"]
    use_charge_embed = model["use_charge_embed"]
    use_spin_embed = model["use_spin_embed"]
    use_zbl = model["zbl_repulsion_bool"]

    mapping = {}

    # Embedding layers
    mapping[
        "params/feature_embeddings_0/Embed_0/embedding"
    ] = "inv_feature_embedding.embedding.weight"
    if model.get("trainable_rbf", False):
        mapping[
            "params/geometry_embeddings_0/rbf_fn/centers"
        ] = "radial_embedding.radial_basis_fn.centers"
        mapping[
            "params/geometry_embeddings_0/rbf_fn/widths"
        ] = "radial_embedding.radial_basis_fn.widths"
    if use_charge_embed and not use_spin_embed:
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_0/embedding"
        ] = "charge_embedding.Wq.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_1/embedding"
        ] = "charge_embedding.Wk"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_2/embedding"
        ] = "charge_embedding.Wv"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_0/kernel"
        ] = "charge_embedding.mlp.1.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_1/kernel"
        ] = "charge_embedding.mlp.3.weight"
    elif use_spin_embed and not use_charge_embed:
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_0/embedding"
        ] = "spin_embedding.Wq.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_1/embedding"
        ] = "spin_embedding.Wk"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_2/embedding"
        ] = "spin_embedding.Wv"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_0/kernel"
        ] = "spin_embedding.mlp.1.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_1/kernel"
        ] = "spin_embedding.mlp.3.weight"
    elif use_charge_embed and use_spin_embed:
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_0/embedding"
        ] = "charge_embedding.Wq.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_1/embedding"
        ] = "charge_embedding.Wk"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Embed_2/embedding"
        ] = "charge_embedding.Wv"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_0/kernel"
        ] = "charge_embedding.mlp.1.weight"
        mapping[
            "params/feature_embeddings_1/ChargeSpinEmbedSparse_0/Residual_0/layers_1/kernel"
        ] = "charge_embedding.mlp.3.weight"
        mapping[
            "params/feature_embeddings_2/ChargeSpinEmbedSparse_0/Embed_0/embedding"
        ] = "spin_embedding.Wq.weight"
        mapping[
            "params/feature_embeddings_2/ChargeSpinEmbedSparse_0/Embed_1/embedding"
        ] = "spin_embedding.Wk"
        mapping[
            "params/feature_embeddings_2/ChargeSpinEmbedSparse_0/Embed_2/embedding"
        ] = "spin_embedding.Wv"
        mapping[
            "params/feature_embeddings_2/ChargeSpinEmbedSparse_0/Residual_0/layers_0/kernel"
        ] = "spin_embedding.mlp.1.weight"
        mapping[
            "params/feature_embeddings_2/ChargeSpinEmbedSparse_0/Residual_0/layers_1/kernel"
        ] = "spin_embedding.mlp.3.weight"

    # Per-layer transformer mappings
    for i in range(num_layers):
        flax_prefix = f"params/layers_{i}/attention_block"
        native_prefix = f"euclidean_transformers.{i}"

        # Radial filters (inv)
        mapping[
            f"{flax_prefix}/radial_filter1_layer_1/kernel"
        ] = f"{native_prefix}.filter_net_inv.mlp_rbf.0.weight"
        mapping[
            f"{flax_prefix}/radial_filter1_layer_1/bias"
        ] = f"{native_prefix}.filter_net_inv.mlp_rbf.0.bias"
        mapping[
            f"{flax_prefix}/radial_filter1_layer_2/kernel"
        ] = f"{native_prefix}.filter_net_inv.mlp_rbf.mlp_rbf_layer_1.0.weight"
        mapping[
            f"{flax_prefix}/radial_filter1_layer_2/bias"
        ] = f"{native_prefix}.filter_net_inv.mlp_rbf.mlp_rbf_layer_1.0.bias"

        # Radial filters (ev)
        mapping[
            f"{flax_prefix}/radial_filter2_layer_1/kernel"
        ] = f"{native_prefix}.filter_net_ev.mlp_rbf.0.weight"
        mapping[
            f"{flax_prefix}/radial_filter2_layer_1/bias"
        ] = f"{native_prefix}.filter_net_ev.mlp_rbf.0.bias"
        mapping[
            f"{flax_prefix}/radial_filter2_layer_2/kernel"
        ] = f"{native_prefix}.filter_net_ev.mlp_rbf.mlp_rbf_layer_1.0.weight"
        mapping[
            f"{flax_prefix}/radial_filter2_layer_2/bias"
        ] = f"{native_prefix}.filter_net_ev.mlp_rbf.mlp_rbf_layer_1.0.bias"

        # Spherical filters (inv)
        mapping[
            f"{flax_prefix}/spherical_filter1_layer_1/kernel"
        ] = f"{native_prefix}.filter_net_inv.mlp_ev.0.weight"
        mapping[
            f"{flax_prefix}/spherical_filter1_layer_1/bias"
        ] = f"{native_prefix}.filter_net_inv.mlp_ev.0.bias"
        mapping[
            f"{flax_prefix}/spherical_filter1_layer_2/kernel"
        ] = f"{native_prefix}.filter_net_inv.mlp_ev.mlp_ev_layer_1.0.weight"
        mapping[
            f"{flax_prefix}/spherical_filter1_layer_2/bias"
        ] = f"{native_prefix}.filter_net_inv.mlp_ev.mlp_ev_layer_1.0.bias"

        # Spherical filters (ev)
        mapping[
            f"{flax_prefix}/spherical_filter2_layer_1/kernel"
        ] = f"{native_prefix}.filter_net_ev.mlp_ev.0.weight"
        mapping[
            f"{flax_prefix}/spherical_filter2_layer_1/bias"
        ] = f"{native_prefix}.filter_net_ev.mlp_ev.0.bias"
        mapping[
            f"{flax_prefix}/spherical_filter2_layer_2/kernel"
        ] = f"{native_prefix}.filter_net_ev.mlp_ev.mlp_ev_layer_1.0.weight"
        mapping[
            f"{flax_prefix}/spherical_filter2_layer_2/bias"
        ] = f"{native_prefix}.filter_net_ev.mlp_ev.mlp_ev_layer_1.0.bias"

        # Attention weights
        mapping[
            f"{flax_prefix}/Wq1"
        ] = f"{native_prefix}.euclidean_attention_block.W_q_inv"
        mapping[
            f"{flax_prefix}/Wk1"
        ] = f"{native_prefix}.euclidean_attention_block.W_k_inv"
        mapping[
            f"{flax_prefix}/Wv1"
        ] = f"{native_prefix}.euclidean_attention_block.W_v_inv"
        mapping[
            f"{flax_prefix}/Wq2"
        ] = f"{native_prefix}.euclidean_attention_block.W_q_ev"
        mapping[
            f"{flax_prefix}/Wk2"
        ] = f"{native_prefix}.euclidean_attention_block.W_k_ev"

        # Exchange block
        mapping[
            f"params/layers_{i}/exchange_block/mlp_layer_2/kernel"
        ] = f"{native_prefix}.interaction_block.linear_layer.weight"
        mapping[
            f"params/layers_{i}/exchange_block/mlp_layer_2/bias"
        ] = f"{native_prefix}.interaction_block.linear_layer.bias"

        # Layer normalization
        if layer_norm_1:
            mapping[
                f"params/layers_{i}/layer_normalization_1/scale"
            ] = f"{native_prefix}.layer_norm_inv_1.weight"
            mapping[
                f"params/layers_{i}/layer_normalization_1/bias"
            ] = f"{native_prefix}.layer_norm_inv_1.bias"
        if layer_norm_2:
            mapping[
                f"params/layers_{i}/layer_normalization_2/scale"
            ] = f"{native_prefix}.layer_norm_inv_2.weight"
            mapping[
                f"params/layers_{i}/layer_normalization_2/bias"
            ] = f"{native_prefix}.layer_norm_inv_2.bias"

        # Residual MLPs
        if residual_mlp_1:
            mapping[
                f"params/layers_{i}/res_mlp_1_layer_1/kernel"
            ] = f"{native_prefix}.mlp_1.1.weight"
            mapping[
                f"params/layers_{i}/res_mlp_1_layer_1/bias"
            ] = f"{native_prefix}.mlp_1.1.bias"
            mapping[
                f"params/layers_{i}/res_mlp_1_layer_2/kernel"
            ] = f"{native_prefix}.mlp_1.3.weight"
            mapping[
                f"params/layers_{i}/res_mlp_1_layer_2/bias"
            ] = f"{native_prefix}.mlp_1.3.bias"
        if residual_mlp_2:
            mapping[
                f"params/layers_{i}/res_mlp_2_layer_1/kernel"
            ] = f"{native_prefix}.mlp_2.1.weight"
            mapping[
                f"params/layers_{i}/res_mlp_2_layer_1/bias"
            ] = f"{native_prefix}.mlp_2.1.bias"
            mapping[
                f"params/layers_{i}/res_mlp_2_layer_2/kernel"
            ] = f"{native_prefix}.mlp_2.3.weight"
            mapping[
                f"params/layers_{i}/res_mlp_2_layer_2/bias"
            ] = f"{native_prefix}.mlp_2.3.bias"

    # Output layers
    mapping[
        "params/observables_0/energy_dense_regression/kernel"
    ] = "atomic_energy_output_block.layers.0.weight"
    mapping[
        "params/observables_0/energy_dense_regression/bias"
    ] = "atomic_energy_output_block.layers.0.bias"
    mapping[
        "params/observables_0/energy_dense_final/kernel"
    ] = "atomic_energy_output_block.final_layer.weight"
    mapping[
        "params/observables_0/energy_dense_final/bias"
    ] = "atomic_energy_output_block.final_layer.bias"
    if energy_learn_atomic_type_shifts:
        mapping[
            "params/observables_0/energy_offset"
        ] = "atomic_energy_output_block.energy_shifts"
    if energy_learn_atomic_type_scales:
        mapping[
            "params/observables_0/atomic_scales"
        ] = "atomic_energy_output_block.energy_scales.weight"

    params_obs = "params/observables_0/"
    if use_zbl:
        mapping[f"{params_obs}zbl_repulsion/a1"] = "zbl_repulsion.a1_raw"
        mapping[f"{params_obs}zbl_repulsion/a2"] = "zbl_repulsion.a2_raw"
        mapping[f"{params_obs}zbl_repulsion/a3"] = "zbl_repulsion.a3_raw"
        mapping[f"{params_obs}zbl_repulsion/a4"] = "zbl_repulsion.a4_raw"
        mapping[f"{params_obs}zbl_repulsion/c1"] = "zbl_repulsion.c1_raw"
        mapping[f"{params_obs}zbl_repulsion/c2"] = "zbl_repulsion.c2_raw"
        mapping[f"{params_obs}zbl_repulsion/c3"] = "zbl_repulsion.c3_raw"
        mapping[f"{params_obs}zbl_repulsion/c4"] = "zbl_repulsion.c4_raw"
        mapping[f"{params_obs}zbl_repulsion/p"] = "zbl_repulsion.p_raw"
        mapping[f"{params_obs}zbl_repulsion/d"] = "zbl_repulsion.d_raw"

    # Partial-charge head
    mapping[
        f"{params_obs}electrostatic_energy/partial_charges/Embed_0/embedding"
    ] = "partial_charges_output_block.atomic_embedding.weight"
    mapping[
        f"{params_obs}electrostatic_energy/partial_charges/charge_dense_regression_vec/kernel"
    ] = "partial_charges_output_block.transform_inv_features.0.weight"
    mapping[
        f"{params_obs}electrostatic_energy/partial_charges/charge_dense_regression_vec/bias"
    ] = "partial_charges_output_block.transform_inv_features.0.bias"
    mapping[
        f"{params_obs}electrostatic_energy/partial_charges/charge_dense_final_vec/kernel"
    ] = "partial_charges_output_block.transform_inv_features.2.weight"
    mapping[
        f"{params_obs}electrostatic_energy/partial_charges/charge_dense_final_vec/bias"
    ] = "partial_charges_output_block.transform_inv_features.2.bias"

    # Legacy Hirshfeld head
    mapping[
        "params/observables_2/Embed_0/embedding"
    ] = "hirshfeld_output_block.v_shift_embedding.weight"
    mapping[
        "params/observables_2/Embed_1/embedding"
    ] = "hirshfeld_output_block.q_embedding.weight"
    mapping[
        "params/observables_2/hirshfeld_ratios_dense_regression/kernel"
    ] = "hirshfeld_output_block.transform_features.0.weight"
    mapping[
        "params/observables_2/hirshfeld_ratios_dense_regression/bias"
    ] = "hirshfeld_output_block.transform_features.0.bias"
    mapping[
        "params/observables_2/hirshfeld_ratios_dense_final/kernel"
    ] = "hirshfeld_output_block.transform_features.2.weight"
    mapping[
        "params/observables_2/hirshfeld_ratios_dense_final/bias"
    ] = "hirshfeld_output_block.transform_features.2.bias"

    return mapping
