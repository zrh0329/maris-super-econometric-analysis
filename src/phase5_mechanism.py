"""Phase 5: Mechanism analysis -- mediation + moderation.

Stores full regression model results (not just summaries) so
phase9_output can build proper regression-style tables.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .context import AnalysisContext
from .utils import extract_model_stats


def mechanism_analysis(ctx: AnalysisContext) -> AnalysisContext:
    """Phase 5 with auto-iteration and full model storage."""
    ctx.log_step("Phase 5", "Starting mechanism analysis...")
    if ctx.data is None:
        return ctx

    df = ctx.data.dropna(subset=[ctx.y, ctx.x] + ctx.controls)
    ctrls = [c for c in ctx.controls if c in df.columns]

    # -- Mediation --
    med_candidates = _build_list(ctx.mediator, ctx.config.candidate_mediators, df.columns)
    ctx.mediation_iterations = 0
    for med in med_candidates:
        if med not in df.columns:
            continue
        ctx.mediation_iterations += 1
        ctx.log_step("Phase 5", f"Mediation attempt {ctx.mediation_iterations}: '{med}'")
        ctx.mediation_results = _run_mediation_full(ctx, df, med, ctrls)
        if ctx.mediation_results.get('sobel_pvalue', 1.0) < ctx.config.p_threshold:
            ctx.mediation_final_mediator = med
            ctx.log_step("Phase 5", f"[PASS] Mediation via '{med}': Sobel p={ctx.mediation_results['sobel_pvalue']:.4f}")
            break
        ctx.log_step("Phase 5", f"Mediation not sig via '{med}'. Sobel p={ctx.mediation_results.get('sobel_pvalue',1):.4f}")
    else:
        ctx.mediation_final_mediator = med_candidates[-1] if med_candidates else None
    pass  # table saved in Phase 9

    # -- Moderation --
    mod_candidates = _build_list(ctx.moderator, ctx.config.candidate_moderators, df.columns)
    ctx.moderation_iterations = 0
    for mod in mod_candidates:
        if mod not in df.columns:
            continue
        ctx.moderation_iterations += 1
        ctx.log_step("Phase 5", f"Moderation attempt {ctx.moderation_iterations}: '{mod}'")
        ctx.moderation_results = _run_moderation_full(ctx, df, mod, ctrls)
        if ctx.moderation_results.get('interaction_significant'):
            ctx.moderation_final_moderator = mod
            ctx.log_step("Phase 5", f"[PASS] Moderation via '{mod}': p={ctx.moderation_results['interaction_pvalue']:.4f}")
            break
        ctx.log_step("Phase 5", f"Moderation not sig via '{mod}'. p={ctx.moderation_results.get('interaction_pvalue',1):.4f}")
    else:
        ctx.moderation_final_moderator = mod_candidates[-1] if mod_candidates else None
    pass  # table saved in Phase 9

    return ctx


def _build_list(primary, candidates, valid_cols):
    result = []
    if primary and primary in valid_cols:
        result.append(primary)
    for c in candidates:
        if c not in result and c in valid_cols:
            result.append(c)
    return result


def _run_mediation_full(ctx, df, mediator, ctrls) -> dict:
    """Run 3-step mediation and store full model results."""
    y, x, m = ctx.y, ctx.x, mediator
    results = {}

    X_ctrl = pd.concat([df[[x]], df[ctrls]], axis=1) if ctrls else df[[x]]

    # Step1: Y ~ X + controls
    s1_X = sm.add_constant(X_ctrl.dropna())
    s1 = sm.OLS(df.loc[s1_X.index, y], s1_X).fit(cov_type='HC1')
    results['total_effect_c'] = s1.params[x]
    results['c_pvalue'] = s1.pvalues[x]
    results['step_models'] = {'step1': extract_model_stats(s1)}

    # Step2: M ~ X + controls
    s2_X = sm.add_constant(X_ctrl.dropna())
    s2_y = df.loc[s2_X.index, m]
    s2 = sm.OLS(s2_y, s2_X).fit(cov_type='HC1')
    a = s2.params[x]; sa = s2.bse[x]
    results['path_a'] = a; results['a_pvalue'] = s2.pvalues[x]
    results['step_models']['step2'] = extract_model_stats(s2)

    # Step3: Y ~ X + M + controls (exclude mediator from controls to avoid dup)
    s3_ctrls = [c for c in ctrls if c != m]
    s3_vars = [x, m] + s3_ctrls
    s3_X = sm.add_constant(df[s3_vars].dropna())
    s3 = sm.OLS(df.loc[s3_X.index, y], s3_X).fit(cov_type='HC1')
    b = s3.params[m]; sb = s3.bse[m]
    results['path_b'] = b; results['b_pvalue'] = s3.pvalues[m]
    results['direct_effect_c_prime'] = s3.params[x]
    # Store X and M coefficients separately for table
    s3_X_stats = extract_model_stats(s3)
    results['step_models']['step3_X'] = {
        'params': {x: s3.params[x]}, 'bse': {x: s3.bse[x]},
        'pvalues': {x: s3.pvalues[x]},
        'rsquared': s3.rsquared, 'nobs': int(s3.nobs)
    }
    results['step_models']['step3_M'] = {
        'params': {m: s3.params[m]}, 'bse': {m: s3.bse[m]},
        'pvalues': {m: s3.pvalues[m]},
        'rsquared': s3.rsquared, 'nobs': int(s3.nobs)
    }

    # Sobel
    indirect = float(a) * float(b)
    se_indirect = float(np.sqrt(float(a)**2 * float(sb)**2 + float(b)**2 * float(sa)**2))
    from scipy.stats import norm
    z_sobel = indirect / se_indirect if se_indirect > 0 else np.nan
    results['indirect_effect_ab'] = indirect
    results['sobel_z'] = z_sobel
    results['sobel_pvalue'] = 2*(1-norm.cdf(abs(z_sobel))) if not np.isnan(z_sobel) else np.nan
    results['mediation_ratio'] = indirect / results['total_effect_c'] if results['total_effect_c'] != 0 else 0
    results['mediation_type'] = 'full' if s3.pvalues.get(x, 1) > 0.05 else 'partial'

    # Bootstrap
    try:
        boot = []
        rng = np.random.default_rng(ctx.config.random_seed); n = len(df)
        for _ in range(ctx.config.bootstrap_reps):
            idx = rng.choice(n, size=n, replace=True)
            bdf = df.iloc[idx]
            try:
                ba = sm.OLS(bdf[m], sm.add_constant(bdf[[x]])).fit().params[x]
                bb = sm.OLS(bdf[y], sm.add_constant(bdf[[x, m]])).fit().params[m]
                boot.append(ba * bb)
            except: continue
        if boot:
            arr = np.array(boot)
            results['bootstrap_ci_95'] = (np.percentile(arr, 2.5), np.percentile(arr, 97.5))
            results['bootstrap_sig'] = not (results['bootstrap_ci_95'][0] <= 0 <= results['bootstrap_ci_95'][1])
    except: pass

    return results


def _run_moderation_full(ctx, df, moderator, ctrls) -> dict:
    """Run moderation and store full model results."""
    y, x, w = ctx.y, ctx.x, moderator
    results = {}

    # Exclude moderator from controls to avoid duplicates
    mod_ctrls = [c for c in ctrls if c != w]

    x_c = df[x] - df[x].mean()
    w_c = df[w] - df[w].mean()
    interaction = x_c * w_c

    # Main effects model
    main_df = pd.DataFrame({x: df[x], w: df[w]})
    for c in mod_ctrls:
        main_df[c] = df[c]
    main_df = sm.add_constant(main_df.dropna())
    m_main = sm.OLS(df.loc[main_df.index, y], main_df).fit(cov_type='HC1')

    # Interaction model
    int_df = pd.DataFrame({x: df[x], w: df[w], 'XxW': interaction})
    for c in mod_ctrls:
        int_df[c] = df[c]
    int_df = sm.add_constant(int_df.dropna())
    m_int = sm.OLS(df.loc[int_df.index, y], int_df).fit(cov_type='HC1')

    results['full_model'] = {
        'main': extract_model_stats(m_main),
        'interaction': extract_model_stats(m_int),
    }
    results['interaction_coef'] = m_int.params.get('XxW', np.nan)
    results['interaction_pvalue'] = m_int.pvalues.get('XxW', 1.0)
    results['interaction_significant'] = results['interaction_pvalue'] < ctx.config.p_threshold
    results['interaction_direction'] = 'enhance' if results['interaction_coef'] > 0 else 'weaken'

    # Simple slopes
    w_sd = df[w].std(); w_mean = df[w].mean()
    for label, w_val in [("low_-1SD", w_mean - w_sd), ("high_+1SD", w_mean + w_sd)]:
        w_dev = w_val - w_mean
        me = m_int.params[x] + m_int.params.get('XxW', 0) * w_dev
        try:
            cov = m_int.cov_params()
            var_me = (cov.loc[x, x] + w_dev**2 * cov.loc['XxW', 'XxW']
                      + 2 * w_dev * cov.loc[x, 'XxW'])
            se_me = np.sqrt(var_me)
            t_me = me / se_me
            from scipy.stats import t as tdist
            p_me = 2 * (1 - tdist.cdf(abs(t_me), m_int.df_resid))
        except:
            se_me, t_me, p_me = np.nan, np.nan, np.nan
        results[f'simple_slope_{label}'] = {'w_value': w_val, 'marginal_effect': me,
                                              'se': se_me, 't': t_me, 'p': p_me}

    return results


# Tables saved in Phase 9 (centralized output)
