# Olist 訂單風險預測模型 (Olist Order Risk Prediction)

這是一個基於 Kaggle 上公開的 [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 數據集所建立的機器學習專案。本專案的主要目標是預測電子商務平台上的**高風險訂單**，高風險訂單定義為「最終被取消的訂單」或「客戶給予 2 分（含）以下低評分的訂單」。

透過建立這樣的預測模型，電商平台能夠及早識別出可能產生客訴或取消的高風險交易，從而進行預防性處理（如：改善物流、主動關懷客戶等）。

## 專案特色與流程

本專案將整個資料處理與建模過程封裝在 `Classifier.py` 腳本中，包含了以下幾個主要階段：

1. **資料讀取與整合 (Data Merging)**
   - 讀取多個相關的 CSV 數據表（訂單、項目、產品、評價、品類翻譯等）。
   - 透過 `order_id`、`product_id` 等鍵值，將多張表單進行關聯與合併 (Merge)，形成一個完整的寬表。

2. **特徵工程與標籤定義 (Feature Engineering)**
   - **標籤 (Target) 定義**：將訂單狀態為 `canceled` 或客戶評價分數 `<= 2` 的訂單標記為高風險 (`is_high_risk = 1`)，其餘為正常 (`0`)。
   - **特徵工程明細**：
     本專案透過基礎特徵提取、進階交互特徵與目標編碼，全面量化訂單在價格、體積、物流以及商品品類上的潛在風險：

     | 特徵名稱 | 類型 | 計算公式 / 來源 | 業務邏輯與說明 |
     | :--- | :--- | :--- | :--- |
     | `price` | 基礎 | 原始欄位 | 商品售價，高價商品可能伴隨更嚴格的期待值或更高的詐騙風險。 |
     | `freight_value` | 基礎 | 原始欄位 | 訂單運費金額，反映基礎物流成本。 |
     | `product_weight_g` | 基礎 | 原始欄位 | 商品重量（公克）。 |
     | `purchase_hour` | 基礎 | `order_purchase_timestamp` 的小時數 | 捕捉下單的時間規律（0-23 時），用以分析深夜/日間用戶的風險差異。 |
     | `est_delivery_duration` | 基礎 | `order_estimated_delivery_date` - `order_purchase_timestamp` 的天數差 | 預估運送天數。過長的預期等待時間會顯著增加客戶退單或給予低評分的機率。 |
     | `product_volume_cm3` | 基礎 | 商品之 `長 × 寬 × 高` | 產品體積。大體積商品易在物流中受損，或增加配送困難度。 |
     | `freight_ratio` | 基礎 | `freight_value / (price + freight_value)` | 運費佔總花費的比例。運費佔比過高會降低消費者的滿意度與性價比感受。 |
     | `price_per_gram` | 進階 | `price / (product_weight_g + 1e-5)` | 單位重量價格。用以區分高單價精緻商品（如珠寶）與低單價笨重商品（如建材）。 |
     | `logistics_friction` | 進階 | `freight_value × est_delivery_duration` | 物流摩擦力指標。結合物流成本與時間長度，全面量化遠距離或高複雜配送的潛在摩擦。 |
     | `product_density` | 進階 | `product_weight_g / (product_volume_cm3 + 1e-5)` | 產品密度。用來區分「大而輕（易碎、包裝空洞）」與「小而重（結構緊密）」的產品物理特性。 |
     | `freight_per_km_approx` | 進階 | `freight_value / (est_delivery_duration + 1)` | 日均運費成本。近似代表每日配送所消耗的運費，衡量配送的性價比與效率。 |
     | `cat_risk_score` | 編碼 | 對 `product_category_name_english` 進行 Target Encoding | 品類風險評分。計算該品類在訓練集中的高風險訂單比例，若無歷史紀錄則預設填補為 `0.16`（整體平均）。嚴格進行訓練/測試集分離，防止資料穿越。 |

3. **模型架構：模型堆疊 (Model Stacking)**
   - 採用 Stacking 架構提升預測穩定性。
   - **Level 0 (基礎模型)**：使用支援 GPU 加速的 XGBoost 隨機森林 (`XGBRFClassifier`)，並透過 Stratified 5-Fold 交叉驗證生成 Out-of-Fold (OOF) 的機率特徵，避免 Overfitting。
   - **Level 1 (Meta-Learner)**：將 Level 0 輸出的機率特徵與原始特徵結合，輸入給最終的 XGBoost 分類器進行預測。

4. **自動化調參與 GPU 加速 (AutoML & GPU Acceleration)**
   - 引入 **Optuna** 進行自動化貝葉斯最佳化調參，針對 Meta-Learner 尋找最佳超參數。
   - **全面 GPU 加速**：整個訓練流程（包含 Level 0 隨機森林與 Level 1 分類器）皆啟用 GPU 運算 (`device='cuda'`, `tree_method='hist'`)，大幅縮短訓練時間。同時內建設備切換機制，完美解決 CPU DataFrame 預測時產生的 Device Mismatch 警告。
   - 目標設定為最大化 **PR-AUC (Precision-Recall Area Under Curve)**，並調整 `scale_pos_weight` 來應對正負樣本不平衡的問題。

5. **模型訓練與驗證 (Model Training)**
   - 使用分層抽樣 (Stratified Split) 將資料集切分為訓練集與測試集 (80/20)。
   - 在 Level 1 訓練過程中加入 Early Stopping 機制，防止 Meta-Learner 過擬合。

6. **視覺化診斷 (Diagnostics)**
   - 輸出分類報告 (Classification Report) 與 PR-AUC 分數。
   - 自動繪製並顯示**混淆矩陣 (Confusion Matrix)**。
   - 繪製 **Top 15 特徵重要性圖表 (Feature Importance)**，幫助解釋模型決策的關鍵因素。

## 檔案結構

請確保執行環境的同一目錄下包含以下 Olist 數據集檔案：

*   `Classifier.py`: 主程式腳本。
*   `olist_orders_dataset.csv`
*   `olist_order_items_dataset.csv`
*   `olist_products_dataset.csv`
*   `olist_order_reviews_dataset.csv`
*   `product_category_name_translation.csv`
*   *(其他 Olist 相關 CSV 資料...)*

## 環境與套件依賴 (Prerequisites)

執行此專案需要 Python 3.x 環境，並安裝以下套件：

*   `pandas`
*   `numpy`
*   `xgboost`
*   `optuna`
*   `matplotlib`
*   `seaborn`
*   `scikit-learn`

你可以透過 pip 安裝所需套件：
```bash
pip install pandas numpy xgboost optuna matplotlib seaborn scikit-learn
```

## 如何執行 (How to Run)

在確保所有資料集 CSV 檔案與 `Classifier.py` 位於同一個資料夾，且已安裝所需依賴後，直接執行該 Python 腳本即可：

```bash
python Classifier.py
```

程式將會自動輸出：
1. Optuna 調參過程。
2. 尋找到的最佳參數組合。
3. 測試集上的最終分類報告與 PR-AUC 分數。
4. 彈出視窗顯示「混淆矩陣」與「特徵重要性」圖表。
