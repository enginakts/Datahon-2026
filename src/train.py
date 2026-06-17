import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import pickle
import os
import sys
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')

# Import custom preprocessor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import Preprocessor

def main():
    train_path = r"c:\Users\engin\Desktop\datathon-2026\train.csv"
    model_dir = r"c:\Users\engin\Desktop\datathon-2026\models"
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading training data...", flush=True)
    df = pd.read_csv(train_path)
    
    # 1. Clean the 36 target outliers globally (32 outliers + 4 extra typos)
    print("Cleaning 36 target outliers...", flush=True)
    outliers_to_drop = [
        5694, 7148, 613, 6128, 5296, 3408, 9361, 8806, 2033, 6623, 
        5921, 8758, 9266, 841, 4258, 4500, 6150, 7206, 4548, 5977, 
        942, 6613, 8335, 5736, 9741, 8371, 9359, 7516, 5991, 9312, 
        6390, 2931, 620, 1972, 1529, 2438
    ]
    df = df.drop(index=outliers_to_drop).reset_index(drop=True)
    print(f"Cleaned training dataset size: {df.shape}", flush=True)
    
    # 2. Fit & Save Preprocessor
    print("Fitting preprocessor...", flush=True)
    preprocessor = Preprocessor()
    preprocessor.fit(df)
    preprocessor.save(os.path.join(model_dir, "preprocessor.pkl"))
    print("Preprocessor saved successfully.", flush=True)
    
    # Transform raw data
    df_processed = preprocessor.transform(df)
    
    # Extract features and target
    X_base = df_processed.copy()
    if 'career_success_score' in X_base.columns:
        X_base = X_base.drop(columns=['career_success_score'])
    y = df_processed['career_success_score']
    is_100 = (y == 100.0).astype(int)
    text = df['mentor_feedback_text'].fillna("")
    
    # 3. Setup CV
    print("Setting up 5-fold Stratified CV...", flush=True)
    binner = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='quantile')
    target_bins = binner.fit_transform(y.values.reshape(-1, 1)).ravel()
    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Generate kw_sentiment
    text_lower = text.str.lower()
    sentiment_weights = preprocessor.sentiment_weights
    kw_sentiment = pd.Series(0.0, index=df.index)
    for word, w in sentiment_weights.items():
         kw_sentiment += text_lower.str.count(word) * w
         
    # Extract word and char TF-IDF vectorizers
    print("Fitting global word and char TF-IDF vectorizers...", flush=True)
    tfidf_word = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    X_word_all = tfidf_word.fit_transform(text)
    
    tfidf_char = TfidfVectorizer(analyzer='char', max_features=3000, ngram_range=(3, 5), sublinear_tf=True)
    X_char_all = tfidf_char.fit_transform(text)
    
    # Save TF-IDF vectorizers
    with open(os.path.join(model_dir, "tfidf_word.pkl"), "wb") as f:
        pickle.dump(tfidf_word, f)
    with open(os.path.join(model_dir, "tfidf_char.pkl"), "wb") as f:
        pickle.dump(tfidf_char, f)
    print("TF-IDF vectorizers saved successfully.", flush=True)
    
    # Setup arrays for OOF predictions
    oof_lgb = np.zeros(len(y))
    oof_xgb = np.zeros(len(y))
    oof_cat = np.zeros(len(y))
    oof_ridge_all = np.zeros(len(y))
    oof_cat_text = np.zeros(len(y))
    oof_prob_100 = np.zeros(len(y))
    
    # Tuned hyperparameters
    lgb_params = {
        'objective': 'regression', 'metric': 'rmse', 'n_estimators': 1200,
        'learning_rate': 0.0429605936734679, 'num_leaves': 22, 'max_depth': 6,
        'min_child_samples': 27, 'feature_fraction': 0.8412898723505324, 'bagging_fraction': 0.7915296604588381,
        'bagging_freq': 1, 'reg_alpha': 0.11935082444405958, 'reg_lambda': 2.110948934317584,
        'random_state': 42, 'verbosity': -1, 'n_jobs': 8
    }
    
    xgb_params = {
        'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'n_estimators': 1200,
        'learning_rate': 0.012393408449212063, 'max_depth': 6, 'subsample': 0.7798963449501185, 
        'colsample_bytree': 0.7939513170222083, 'reg_alpha': 0.135059960454219, 'reg_lambda': 1.7656928138857526,
        'random_state': 42, 'verbosity': 0, 'n_jobs': 8
    }
    
    cat_params = {
        'loss_function': 'RMSE', 'iterations': 1800,
        'learning_rate': 0.02465106612151578, 'depth': 7, 'l2_leaf_reg': 3.3970033182718335,
        'random_seed': 42, 'verbose': False, 'thread_count': 8
    }
    
    print("\nRunning leakage-free stacked CV training...", flush=True)
    for fold, (train_idx, val_idx) in enumerate(cv_outer.split(X_base, target_bins)):
        print(f"\n--- Fold {fold+1}/5 ---", flush=True)
        
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        is_100_train = is_100.iloc[train_idx]
        X_tab_train = X_base.iloc[train_idx].copy()
        X_tab_val = X_base.iloc[val_idx].copy()
        
        inner_bins = target_bins[train_idx]
        cv_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        
        # A. Scale tabular features
        scaler = StandardScaler()
        X_tab_tr_scaled = scaler.fit_transform(X_tab_train)
        X_tab_va_scaled = scaler.transform(X_tab_val)
        with open(os.path.join(model_dir, f"scaler_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(scaler, f)
            
        # B. Word TF-IDF Ridge
        print("  Generating word text Ridge predictions...", flush=True)
        inner_word_preds = np.zeros(len(train_idx))
        X_word_train_fold = X_word_all[train_idx]
        for inner_train_idx_loc, inner_val_idx_loc in cv_inner.split(X_word_train_fold, inner_bins):
            ridge_w = Ridge(alpha=5.3)
            ridge_w.fit(X_word_train_fold[inner_train_idx_loc], y_train.iloc[inner_train_idx_loc])
            inner_word_preds[inner_val_idx_loc] = ridge_w.predict(X_word_train_fold[inner_val_idx_loc])
            
        ridge_w_full = Ridge(alpha=5.3)
        ridge_w_full.fit(X_word_train_fold, y_train)
        val_word_preds = ridge_w_full.predict(X_word_all[val_idx])
        with open(os.path.join(model_dir, f"ridge_w_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(ridge_w_full, f)
            
        # C. Char TF-IDF Ridge
        print("  Generating char text Ridge predictions...", flush=True)
        inner_char_preds = np.zeros(len(train_idx))
        X_char_train_fold = X_char_all[train_idx]
        for inner_train_idx_loc, inner_val_idx_loc in cv_inner.split(X_char_train_fold, inner_bins):
            ridge_c = Ridge(alpha=5.3)
            ridge_c.fit(X_char_train_fold[inner_train_idx_loc], y_train.iloc[inner_train_idx_loc])
            inner_char_preds[inner_val_idx_loc] = ridge_c.predict(X_char_train_fold[inner_val_idx_loc])
            
        ridge_c_full = Ridge(alpha=5.3)
        ridge_c_full.fit(X_char_train_fold, y_train)
        val_char_preds = ridge_c_full.predict(X_char_all[val_idx])
        with open(os.path.join(model_dir, f"ridge_c_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(ridge_c_full, f)
            
        # D. Combined Ridge
        X_comb_tr = hstack([csr_matrix(X_tab_tr_scaled), X_word_train_fold, X_char_train_fold]).tocsr()
        X_comb_va = hstack([csr_matrix(X_tab_va_scaled), X_word_all[val_idx], X_char_all[val_idx]]).tocsr()
        
        ridge_all = Ridge(alpha=22.1)
        ridge_all.fit(X_comb_tr, y_train)
        oof_ridge_all[val_idx] = ridge_all.predict(X_comb_va)
        with open(os.path.join(model_dir, f"ridge_all_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(ridge_all, f)
            
        # E. Tabular Ridge (alpha = 5.3)
        print("  Generating tabular Ridge predictions...", flush=True)
        inner_tab_ridge_preds = np.zeros(len(train_idx))
        for inner_train_idx_loc, inner_val_idx_loc in cv_inner.split(X_tab_tr_scaled, inner_bins):
            ridge_tab_inner = Ridge(alpha=5.3)
            ridge_tab_inner.fit(X_tab_tr_scaled[inner_train_idx_loc], y_train.iloc[inner_train_idx_loc])
            inner_tab_ridge_preds[inner_val_idx_loc] = ridge_tab_inner.predict(X_tab_tr_scaled[inner_val_idx_loc])
            
        ridge_tab_full = Ridge(alpha=5.3)
        ridge_tab_full.fit(X_tab_tr_scaled, y_train)
        val_tab_ridge_preds = ridge_tab_full.predict(X_tab_va_scaled)
        with open(os.path.join(model_dir, f"ridge_tab_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(ridge_tab_full, f)
            
        # F. prob_100
        print("  Generating prob_100 predictions...", flush=True)
        inner_prob_preds = np.zeros(len(train_idx))
        for inner_train_idx_loc, inner_val_idx_loc in cv_inner.split(X_tab_train, inner_bins):
            clf_inner = cb.CatBoostClassifier(iterations=800, learning_rate=0.03, depth=6, random_seed=42, verbose=False, thread_count=8)
            clf_inner.fit(X_tab_train.iloc[inner_train_idx_loc], is_100_train.iloc[inner_train_idx_loc])
            inner_prob_preds[inner_val_idx_loc] = clf_inner.predict_proba(X_tab_train.iloc[inner_val_idx_loc])[:, 1]
            
        clf_full = cb.CatBoostClassifier(iterations=800, learning_rate=0.03, depth=6, random_seed=42, verbose=False, thread_count=8)
        clf_full.fit(X_tab_train, is_100_train)
        oof_prob_100[val_idx] = clf_full.predict_proba(X_tab_val)[:, 1]
        with open(os.path.join(model_dir, f"clf_100_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(clf_full, f)
            
        # G. Prepare tree datasets
        X_train_trees = X_tab_train.copy()
        X_val_trees = X_tab_val.copy()
        X_train_trees['tfidf_word_pred'] = inner_word_preds
        X_val_trees['tfidf_word_pred'] = val_word_preds
        X_train_trees['tfidf_char_pred'] = inner_char_preds
        X_val_trees['tfidf_char_pred'] = val_char_preds
        X_train_trees['tab_ridge_pred'] = inner_tab_ridge_preds
        X_val_trees['tab_ridge_pred'] = val_tab_ridge_preds
        X_train_trees['prob_100'] = inner_prob_preds
        X_val_trees['prob_100'] = oof_prob_100[val_idx]
        
        # H. Fit LGB, XGB, CAT
        print("  Training LightGBM, XGBoost, CatBoost...", flush=True)
        model_lgb = lgb.LGBMRegressor(**lgb_params)
        model_lgb.fit(X_train_trees, y_train, eval_set=[(X_val_trees, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_lgb[val_idx] = np.clip(model_lgb.predict(X_val_trees), 0.0, 100.0)
        with open(os.path.join(model_dir, f"lgb_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model_lgb, f)
            
        model_xgb = xgb.XGBRegressor(**xgb_params)
        model_xgb.fit(X_train_trees, y_train, eval_set=[(X_val_trees, y_val)], verbose=False)
        oof_xgb[val_idx] = np.clip(model_xgb.predict(X_val_trees), 0.0, 100.0)
        with open(os.path.join(model_dir, f"xgb_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model_xgb, f)
            
        model_cat = cb.CatBoostRegressor(**cat_params)
        model_cat.fit(X_train_trees, y_train, eval_set=[(X_val_trees, y_val)], early_stopping_rounds=50, verbose=False)
        oof_cat[val_idx] = np.clip(model_cat.predict(X_val_trees), 0.0, 100.0)
        with open(os.path.join(model_dir, f"cat_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model_cat, f)
            
        # I. Train Advanced CatBoost Text Model
        print("  Training Advanced CatBoost Text model...", flush=True)
        X_cat_text_train = X_train_trees.copy()
        X_cat_text_train['mentor_feedback_text'] = df['mentor_feedback_text'].fillna("").iloc[train_idx]
        
        X_cat_text_val = X_val_trees.copy()
        X_cat_text_val['mentor_feedback_text'] = df['mentor_feedback_text'].fillna("").iloc[val_idx]
        
        cat_text = cb.CatBoostRegressor(
            loss_function='RMSE', iterations=1800, learning_rate=0.035, depth=6, 
            l2_leaf_reg=4.0, random_seed=42, thread_count=8, verbose=False
        )
        cat_text.fit(
            X_cat_text_train, y_train,
            eval_set=(X_cat_text_val, y_val),
            text_features=['mentor_feedback_text'],
            early_stopping_rounds=60,
            verbose=False
        )
        oof_cat_text[val_idx] = np.clip(cat_text.predict(X_cat_text_val), 0.0, 100.0)
        with open(os.path.join(model_dir, f"cat_text_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(cat_text, f)
            
        print(f"Fold {fold+1} training completed.", flush=True)
        
    oof_ridge_all = np.clip(oof_ridge_all, 0.0, 100.0)
    
    # 4. Joint Optuna Optimization
    print("\nRunning joint Optuna optimization for blend weights + post-processing...", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def objective(trial):
        w_lgb = trial.suggest_float('w_lgb', 0.0, 1.0)
        w_xgb = trial.suggest_float('w_xgb', 0.0, 1.0)
        w_cat = trial.suggest_float('w_cat', 0.0, 1.0)
        w_ridge = trial.suggest_float('w_ridge', 0.0, 1.0)
        # Constrain text model weight to <= 0.25 to prevent overfitting to comments
        w_cat_text = trial.suggest_float('w_cat_text', 0.0, 0.25)
        
        w_sum = w_lgb + w_xgb + w_cat + w_ridge + w_cat_text
        if w_sum == 0:
            return 999.0
            
        blend = (w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat + 
                 w_ridge * oof_ridge_all + w_cat_text * oof_cat_text) / w_sum
                 
        shift_w = trial.suggest_float('shift_w', 0.0, 2.0)
        shift_power = trial.suggest_float('shift_power', 0.5, 3.0)
        
        prob_factor = oof_prob_100 ** shift_power
        blend_pp = (1.0 - shift_w * prob_factor) * blend + shift_w * prob_factor * 100.0
        blend_pp = np.clip(blend_pp, 0.0, 100.0)
        
        return mean_squared_error(y, blend_pp)
        
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=3000)
    
    best_params = study.best_params
    w_sum = best_params['w_lgb'] + best_params['w_xgb'] + best_params['w_cat'] + best_params['w_ridge'] + best_params['w_cat_text']
    w_lgb = best_params['w_lgb'] / w_sum
    w_xgb = best_params['w_xgb'] / w_sum
    w_cat = best_params['w_cat'] / w_sum
    w_ridge = best_params['w_ridge'] / w_sum
    w_cat_text = best_params['w_cat_text'] / w_sum
    shift_w = best_params['shift_w']
    shift_power = best_params['shift_power']
    
    blend_weights = (w_lgb, w_xgb, w_cat, w_ridge, w_cat_text, shift_w, shift_power)
    with open(os.path.join(model_dir, "blend_weights.pkl"), "wb") as f:
        pickle.dump(blend_weights, f)
        
    print(f"\n=== FINAL ENSEMBLE PERFORMANCE ===")
    print(f"Optimal Blend Weights: LGB={w_lgb:.4f}, XGB={w_xgb:.4f}, CAT={w_cat:.4f}, RIDGE={w_ridge:.4f}, CAT_TEXT={w_cat_text:.4f}", flush=True)
    print(f"Optimal Post-Processing Shift: w={shift_w:.4f}, power={shift_power:.4f}", flush=True)
    best_blend_mse = study.best_value
    print(f"Best CV MSE: {best_blend_mse:.4f} (RMSE: {np.sqrt(best_blend_mse):.4f})", flush=True)
    
if __name__ == "__main__":
    main()
