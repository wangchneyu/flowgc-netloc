def compute_gates(all_cfgs: dict) -> dict:
    if not all_cfgs or not any(v['config']['S']==4 for v in all_cfgs.values()):
        raise ValueError('A complete gate requires S=4 configurations')
    psd_ok = all(
        v["psd_audit"]["psd_violation_pct"] == 0.0
        and v["tables"]["A"]["IGRA_Real_Network"]["K8"]["cholesky_fail_pct"] == 0.0
        for v in all_cfgs.values()
    )
    all_gain_ok = all(v["rel_da_skill_gain_pct"] >= 20.0 for v in all_cfgs.values() if v["config"]["S"]==4)
    weight_names = ["default_ref", "cov_0.00", "cov_0.05", "cov_0.50", "spread_0.00", "spread_0.20", "tv_0.00", "tv_0.10"]
    w_vals = [all_cfgs[k]["tables"]["A"]["IGRA_Real_Network"]["K8"]["combined_norm_rmse"] for k in weight_names if k in all_cfgs]
    w_spread = (max(w_vals) - min(w_vals)) if len(w_vals) == len(weight_names) else None
    s4 = all_cfgs.get("default_ref", {}).get("tables", {}).get("A", {}).get("IGRA_Real_Network", {}).get("K8", {}).get("combined_norm_rmse")
    s1 = all_cfgs.get("scales_1", {}).get("tables", {}).get("A", {}).get("IGRA_Real_Network", {}).get("K8", {}).get("combined_norm_rmse")
    g025 = s4
    g100 = all_cfgs.get("gamma0_1.00", {}).get("tables", {}).get("A", {}).get("IGRA_Real_Network", {}).get("K8", {}).get("combined_norm_rmse")
    return {
        "SENS-1": {"pass": psd_ok, "n_configs": len(all_cfgs)},
        "SENS-2": {
            "pass": bool(all_gain_ok and w_spread is not None and w_spread <= 0.005),
            "min_gain_pct": float(min(v["rel_da_skill_gain_pct"] for v in all_cfgs.values() if v["config"]["S"]==4)),
            "weight_nrmse_spread": w_spread,
        },
        "SENS-3": {
            "pass": bool(s4 is not None and s1 is not None and g100 is not None and s4 < s1 and g025 < g100),
            "s4_vs_s1": [s4, s1],
            "gamma025_vs_100": [g025, g100],
        },
    }
