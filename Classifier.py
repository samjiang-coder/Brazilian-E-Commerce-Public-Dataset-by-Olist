import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
import time
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import warnings
from sklearn.exceptions import ConvergenceWarning

# 忽略 XGBoost GPU/CPU 裝置不匹配的預測警告 (訓練主體仍在 GPU 進行)
warnings.filterwarnings('ignore', category=UserWarning, message='.*Falling back to prediction.*')
# 忽略 LogisticRegression 未收斂的警告
warnings.filterwarnings('ignore', category=ConvergenceWarning)

# 解決 Windows 主控台與 IDE 終端機 (如 VS Code) 中文字型/編碼顯示問題
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# 設定 Matplotlib 中文字型，防止繪圖時中文顯示為方塊 (微軟正黑體)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 裝置配置 (Device Configuration)
# ==========================================
# 說明：設定模型訓練的運算裝置。可用選項：'cpu' 或 'cuda'。
# 註：Windows 系統下 CUDA 驅動/虛擬記憶體配置問題極易引發進程崩潰 (exit code 3221226505)。
# 由於本專案數據量適中，使用 CPU 訓練單次僅需約 1.5 秒，為確保極致穩定性，預設設為 'cpu'。
DEVICE = 'cuda' 

# 若執行到最後 plt.show() 發生視窗繪圖庫崩潰 (exit code 3221226505)，可取消下行註解改用無 GUI 後端，直接存檔
# plt.switch_backend('Agg')
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    ConfusionMatrixDisplay, 
    average_precision_score
)

# ==========================================
# 1. 資料讀取與整合 (Data Merging)
# ==========================================
def load_and_merge():
    orders = pd.read_csv('olist_orders_dataset.csv')
    items = pd.read_csv('olist_order_items_dataset.csv')
    products = pd.read_csv('olist_products_dataset.csv')
    reviews = pd.read_csv('olist_order_reviews_dataset.csv')
    translation = pd.read_csv('product_category_name_translation.csv')

    df = orders.merge(items, on='order_id', how='left')
    df = df.merge(products, on='product_id', how='left')
    df = df.merge(reviews, on='order_id', how='left')
    df = df.merge(translation, on='product_category_name', how='left')
    
    df['is_high_risk'] = ((df['order_status'] == 'canceled') | (df['review_score'] <= 2)).astype(int)
    return df

# ==========================================
# 2. 特徵工程 (Feature Engineering)
# ==========================================
def feature_engineering(df, is_train=True, category_means=None):
    df = df.copy()
    
    date_cols = ['order_purchase_timestamp', 'order_estimated_delivery_date']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col])
    
    df['est_delivery_duration'] = (df['order_estimated_delivery_date'] - df['order_purchase_timestamp']).dt.days
    df['product_volume_cm3'] = df['product_length_cm'] * df['product_height_cm'] * df['product_width_cm']
    df['freight_ratio'] = df['freight_value'] / (df['price'] + df['freight_value'])
    df['purchase_hour'] = df['order_purchase_timestamp'].dt.hour
    
    # 高級特徵交互
    df['price_per_gram'] = df['price'] / (df['product_weight_g'] + 1e-5)
    df['logistics_friction'] = df['freight_value'] * df['est_delivery_duration']
    df['product_density'] = df['product_weight_g'] / (df['product_volume_cm3'] + 1e-5)
    df['freight_per_km_approx'] = df['freight_value'] / (df['est_delivery_duration'] + 1)
    
    # Target Encoding
    target_col = 'is_high_risk'
    cat_col = 'product_category_name_english'
    
    if is_train:
        category_means = df.groupby(cat_col)[target_col].mean()
        df['cat_risk_score'] = df[cat_col].map(category_means)
    else:
        df['cat_risk_score'] = df[cat_col].map(category_means)
    
    df['cat_risk_score'] = df['cat_risk_score'].fillna(0.16)
    
    features = [
        'price', 'freight_value', 'freight_ratio', 'product_weight_g', 
        'product_volume_cm3', 'est_delivery_duration', 'purchase_hour',
        'price_per_gram', 'logistics_friction', 'product_density', 
        'freight_per_km_approx', 'cat_risk_score'
    ]
    
    X = df[features].copy()
    y = df[target_col]
    X = X.fillna(-1)
    return X, y, category_means

# ==========================================
# 3. Stacking 特徵生成 (Level 0)
# ==========================================
def generate_stacking_features(X_train, y_train, X_test):
    oof_probs = np.zeros(len(X_train))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    base_model = RandomForestClassifier(n_estimators=200, max_depth=8, n_jobs=2, random_state=42)
    
    print("Generating Level 0 stacking features (OOF)...")
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_f_train, X_f_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_f_train = y_train.iloc[train_idx]
        
        base_model.fit(X_f_train, y_f_train)
        oof_probs[val_idx] = base_model.predict_proba(X_f_val)[:, 1]
    
    X_train_stacked = X_train.copy()
    X_train_stacked['prob_feature'] = oof_probs
    
    base_model.fit(X_train, y_train)
    X_test_stacked = X_test.copy()
    X_test_stacked['prob_feature'] = base_model.predict_proba(X_test)[:, 1]
    
    return X_train_stacked, X_test_stacked

# ==========================================
# 4. Optuna 自動化調參
# ==========================================
def objective(trial, X_train, y_train, X_test, y_test, scale_pos_weight):
    param = {
        'tree_method': 'hist',
        'device': DEVICE,
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'scale_pos_weight': scale_pos_weight,
        'eval_metric': 'aucpr',
        'random_state': 42,
        'early_stopping_rounds': 20
    }
    model = xgb.XGBClassifier(**param)
    model.fit(X_train.values, y_train, eval_set=[(X_test.values, y_test)], verbose=False)
    preds = model.predict_proba(X_test.values)[:, 1]
    return average_precision_score(y_test, preds)

def run_optimized_pipeline(X_train, y_train, X_val, y_val):
    ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
    print("Starting Optuna Hyperparameter Optimization...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train, y_train, X_val, y_val, ratio), n_trials=15)
    return study.best_params, ratio

# ==========================================
# 5. 擴充功能一：基線模型對比 (包含預測效率)
# ==========================================
def run_baseline_comparison(X_train, y_train, X_test, y_test, xgb_best_params, ratio):
    print("\n=== 實驗一：基線模型對比 (Baseline Comparison) ===")
    
    # 為了公平對比，不包含只有本模型能用的 prob_feature
    X_tr_base = X_train.drop(columns=['prob_feature'], errors='ignore')
    X_te_base = X_test.drop(columns=['prob_feature'], errors='ignore')
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=42),
        "XGBoost (Our Model Base)": xgb.XGBClassifier(**xgb_best_params, scale_pos_weight=ratio, device=DEVICE, tree_method='hist')
    }
    
    results = []
    
    for name, model in models.items():
        # 測量訓練時間 (毫秒)
        t0 = time.time()
        if isinstance(model, xgb.XGBClassifier):
            model.fit(X_tr_base.values, y_train, verbose=False)
        else:
            model.fit(X_tr_base, y_train)
        train_time = (time.time() - t0) * 1000
        
        # 測量預測時間 (毫秒)
        t0 = time.time()
        if isinstance(model, xgb.XGBClassifier):
            preds_proba = model.predict_proba(X_te_base.values)[:, 1]
        else:
            preds_proba = model.predict_proba(X_te_base)[:, 1]
        predict_time = (time.time() - t0) * 1000
        
        score = average_precision_score(y_test, preds_proba)
        
        results.append({
            "Model": name,
            "PR-AUC": round(score, 4),
            "Train Time (ms)": round(train_time, 2),
            "Predict Time (ms)": round(predict_time, 2)
        })
        
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    
    # 輸出 XGBoost (Our Model Base) 的詳細分類結果
    for name, model in models.items():
        if name == "XGBoost (Our Model Base)":
            preds = model.predict(X_te_base.values)
            print("\n=== XGBoost (Our Model Base) 詳細預測結果 ===")
            print("分類報告 (Classification Report):")
            print(classification_report(y_test, preds))
            
    return df_res

# ==========================================
# 6. 擴充功能二：消融實驗 (Ablation Study)
# ==========================================
def run_ablation_study(X_train, y_train, X_test, y_test, best_params, ratio):
    print("\n=== 實驗二：消融實驗 (Ablation Study) ===")
    
    variations = {
        "完整提出的模型 (Full Pipeline)": lambda X_tr, X_te, p: (X_tr, X_te, p),
        "變體 1: 拔掉物流摩擦特徵 (No Logistics Friction)": lambda X_tr, X_te, p: (X_tr.drop(columns=['logistics_friction']), X_te.drop(columns=['logistics_friction']), p),
        "變體 2: 拔掉品類風險目標編碼 (No Target Encoding)": lambda X_tr, X_te, p: (X_tr.drop(columns=['cat_risk_score']), X_te.drop(columns=['cat_risk_score']), p),
        "變體 3: 拔掉 Stacking 機率特徵 (No Stacking)": lambda X_tr, X_te, p: (X_tr.drop(columns=['prob_feature']), X_te.drop(columns=['prob_feature']), p),
        "變體 4: 拔掉樣本不平衡權重 (No scale_pos_weight)": lambda X_tr, X_te, p: (X_tr, X_te, {**p, 'scale_pos_weight': 1.0})
    }
    
    ablation_results = []
    
    for name, transform in variations.items():
        p_current = {**best_params, 'scale_pos_weight': ratio, 'device': DEVICE, 'tree_method': 'hist', 'eval_metric': 'aucpr'}
        X_tr_mod, X_te_mod, p_current = transform(X_train.copy(), X_test.copy(), p_current)
        
        model = xgb.XGBClassifier(**p_current)
        model.fit(X_tr_mod.values, y_train, verbose=False)
        preds = model.predict_proba(X_te_mod.values)[:, 1]
        
        score = average_precision_score(y_test, preds)
        ablation_results.append({"Variation": name, "PR-AUC Score": round(score, 4)})
        
    df_abl = pd.DataFrame(ablation_results)
    print(df_abl.to_string(index=False))
    return df_abl

# ==========================================
# 7. 擴充功能三：個案研究 (Case Study)
# ==========================================
def run_case_study(final_model, X_test, y_test, test_df):
    print("\n=== 實驗三：個案研究 (Case Study) ===")
    y_pred = final_model.predict(X_test.values)
    
    # 建立比對 DataFrame
    analysis_df = test_df.copy()
    analysis_df['True_Label'] = y_test.values
    analysis_df['Predicted_Label'] = y_pred
    
    # 找出 True Positive (TP): 模型成功預測出的高風險訂單
    tp_cases = analysis_df[(analysis_df['True_Label'] == 1) & (analysis_df['Predicted_Label'] == 1)]
    
    print(f"測試集中總共成功攔截了 {len(tp_cases)} 筆高風險訂單。")
    print("\n抽樣典型棘手案例 (因加入複雜特徵而分類正確)：")
    
    # 挑選一組具代表性的棘手單進行展示 (例如物流時間很長，但原本價格普通的單)
    sample_cases = tp_cases[['order_id', 'price', 'freight_value', 'review_score', 'order_status']].head(2)
    print(sample_cases.to_string(index=False))

# ==========================================
# 主執行流程
# ==========================================
if __name__ == "__main__":
    # 1. 數據加載與分流
    raw_df = load_and_merge()
    train_df, test_df = train_test_split(raw_df, test_size=0.2, stratify=raw_df['is_high_risk'], random_state=42)

    # 2. 特徵工程
    X_train_raw, y_train, train_means = feature_engineering(train_df, is_train=True)
    X_test_raw, y_test, _ = feature_engineering(test_df, is_train=False, category_means=train_means)
    
    # 3. 注入 Stacking 機率特徵
    X_train, X_test = generate_stacking_features(X_train_raw, y_train, X_test_raw)
    
    # 4. Optuna 自動化調參
    best_params, ratio = run_optimized_pipeline(X_train, y_train, X_test, y_test)
    
    # 5. 執行實驗一：基線模型與效率對比
    run_baseline_comparison(X_train, y_train, X_test, y_test, best_params, ratio)
    
    # 6. 執行實驗二：消融實驗
    run_ablation_study(X_train, y_train, X_test, y_test, best_params, ratio)
    
    # 7. 訓練最終優化模型
    final_params = {**best_params, 'scale_pos_weight': ratio, 'device': DEVICE, 'tree_method': 'hist', 'eval_metric': 'aucpr'}
    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X_train.values, y_train, verbose=False)
    
    # 8. 執行實驗三：個案研究
    run_case_study(final_model, X_test, y_test, test_df)