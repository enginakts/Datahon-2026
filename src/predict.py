import pandas as pd
import numpy as np
import pickle
import os
import sys
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')

# Import custom preprocessor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import Preprocessor

def main():
    test_path = r"c:\Users\engin\Desktop\datathon-2026\test_x.csv"
    model_dir = r"c:\Users\engin\Desktop\datathon-2026\models"
    
    # 1. Load test data
    print("Loading test data...", flush=True)
    test_df = pd.read_csv(test_path)
    student_ids = test_df['student_id']
    text_test = test_df['mentor_feedback_text'].fillna("")
    
    # 2. Load Preprocessor and transform tabular features
    print("Loading preprocessor and transforming test features...", flush=True)
    preprocessor = Preprocessor.load(os.path.join(model_dir, "preprocessor.pkl"))
    test_processed = preprocessor.transform(test_df)
    
    # Ensure target column is dropped if present
    if 'career_success_score' in test_processed.columns:
        test_processed = test_processed.drop(columns=['career_success_score'])
        
    # 3. Load TF-IDF vectorizers
    print("Loading TF-IDF vectorizers...", flush=True)
    with open(os.path.join(model_dir, "tfidf_word.pkl"), "rb") as f:
        tfidf_word = pickle.load(f)
    with open(os.path.join(model_dir, "tfidf_char.pkl"), "rb") as f:
        tfidf_char = pickle.load(f)
        
    # Extract combined TF-IDF features on test text
    print("Extracting TF-IDF features from test text...", flush=True)
    X_word_test = tfidf_word.transform(text_test)
    X_char_test = tfidf_char.transform(text_test)
    
    # 4. Load blend weights
    with open(os.path.join(model_dir, "blend_weights.pkl"), "rb") as f:
        w_lgb, w_xgb, w_cat, w_ridge, w_cat_text, shift_w, shift_power = pickle.load(f)
    print(f"Optimal ensemble weights: LGB={w_lgb:.4f}, XGB={w_xgb:.4f}, CAT={w_cat:.4f}, RIDGE={w_ridge:.4f}, CAT_TEXT={w_cat_text:.4f}", flush=True)
    print(f"Optimal shift weights: w={shift_w:.4f}, power={shift_power:.4f}", flush=True)
    
    # 5. Load models and make predictions fold by fold
    print("\nPredicting on test set fold by fold...", flush=True)
    final_preds = np.zeros(len(test_df))
    
    for fold in range(5):
        print(f"  Processing fold {fold+1}/5...", flush=True)
        # Load models for this fold
        with open(os.path.join(model_dir, f"scaler_fold_{fold}.pkl"), "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(model_dir, f"ridge_w_fold_{fold}.pkl"), "rb") as f:
            ridge_w = pickle.load(f)
        with open(os.path.join(model_dir, f"ridge_c_fold_{fold}.pkl"), "rb") as f:
            ridge_c = pickle.load(f)
        with open(os.path.join(model_dir, f"ridge_tab_fold_{fold}.pkl"), "rb") as f:
            ridge_tab = pickle.load(f)
        with open(os.path.join(model_dir, f"clf_100_fold_{fold}.pkl"), "rb") as f:
            clf_100 = pickle.load(f)
        with open(os.path.join(model_dir, f"ridge_all_fold_{fold}.pkl"), "rb") as f:
            ridge_all = pickle.load(f)
        with open(os.path.join(model_dir, f"lgb_fold_{fold}.pkl"), "rb") as f:
            lgb_model = pickle.load(f)
        with open(os.path.join(model_dir, f"xgb_fold_{fold}.pkl"), "rb") as f:
            xgb_model = pickle.load(f)
        with open(os.path.join(model_dir, f"cat_fold_{fold}.pkl"), "rb") as f:
            cat_model = pickle.load(f)
        with open(os.path.join(model_dir, f"cat_text_fold_{fold}.pkl"), "rb") as f:
            cat_text = pickle.load(f)
            
        # Scale tabular test features
        X_tab_test_scaled = scaler.transform(test_processed)
        
        # A. Predict tfidf_word_pred and tfidf_char_pred using this fold's Ridge models
        tfidf_word_pred_test = ridge_w.predict(X_word_test)
        tfidf_char_pred_test = ridge_c.predict(X_char_test)
        
        # B. Predict tab_ridge_pred (passed scaled test features)
        tab_ridge_pred_test = ridge_tab.predict(X_tab_test_scaled)
        
        # C. Predict prob_100 using this fold's classifier (passed raw test features)
        prob_100_test = clf_100.predict_proba(test_processed)[:, 1]
        
        # D. Construct tabular + 4 meta-features test dataset for trees
        X_test_trees = test_processed.copy()
        X_test_trees['tfidf_word_pred'] = tfidf_word_pred_test
        X_test_trees['tfidf_char_pred'] = tfidf_char_pred_test
        X_test_trees['tab_ridge_pred'] = tab_ridge_pred_test
        X_test_trees['prob_100'] = prob_100_test
        
        # Predict trees
        pred_lgb = np.clip(lgb_model.predict(X_test_trees), 0.0, 100.0)
        pred_xgb = np.clip(xgb_model.predict(X_test_trees), 0.0, 100.0)
        pred_cat = np.clip(cat_model.predict(X_test_trees), 0.0, 100.0)
        
        # E. Predict combined Ridge model
        X_comb_test = hstack([csr_matrix(X_tab_test_scaled), X_word_test, X_char_test]).tocsr()
        pred_ridge = np.clip(ridge_all.predict(X_comb_test), 0.0, 100.0)
        
        # F. Predict Advanced CatBoost Text model
        X_cat_text_test = X_test_trees.copy()
        X_cat_text_test['mentor_feedback_text'] = text_test
        pred_cat_text = np.clip(cat_text.predict(X_cat_text_test), 0.0, 100.0)
        
        # Blend predictions of this fold
        fold_blend = (w_lgb * pred_lgb + w_xgb * pred_xgb + w_cat * pred_cat + 
                      w_ridge * pred_ridge + w_cat_text * pred_cat_text)
                      
        # Apply probability shift
        prob_factor = prob_100_test ** shift_power
        fold_blend_pp = (1.0 - shift_w * prob_factor) * fold_blend + shift_w * prob_factor * 100.0
        fold_blend_pp = np.clip(fold_blend_pp, 0.0, 100.0)
        
        # Accumulate fold prediction
        final_preds += fold_blend_pp / 5.0
        
    final_preds = np.clip(final_preds, 0.0, 100.0)
    
    # 6. Save submission
    sub_df = pd.DataFrame({
        'student_id': student_ids,
        'career_success_score': final_preds
    })
    
    sub_path = r"c:\Users\engin\Desktop\datathon-2026\submission.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"\nSuccessfully saved submission to {sub_path}", flush=True)
    print("Submission Head:", flush=True)
    print(sub_df.head(), flush=True)
    print("Submission shape:", sub_df.shape, flush=True)
    
if __name__ == "__main__":
    main()
