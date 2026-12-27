import pandas as pd
import numpy as np
from src.utils import calculate_metrics
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def predict_mean_baseline(train_df, target_df): #mean sales per product
    product_means = train_df.groupby('unique_id')['sales'].mean()
    global_mean = train_df['sales'].mean()
    
    preds = target_df['unique_id'].map(product_means).fillna(global_mean)
    return preds.values


def predict_median_baseline(train_df, target_df):
    #median sales per product
    product_medians = train_df.groupby('unique_id')['sales'].median()
    global_median = train_df['sales'].median()
    
    preds = target_df['unique_id'].map(product_medians).fillna(global_median)
    return preds.values



def train_baseline_models(train_part, val_part):
    val_weights = val_part['weight'].values

    y_val = val_part['sales'].values
    
    pred_mean = predict_mean_baseline(train_part, val_part)
    pred_median = predict_median_baseline(train_part, val_part)
    res_mean = calculate_metrics(y_val, pred_mean, val_weights)
    res_median = calculate_metrics(y_val, pred_median, val_weights)
    results_df = pd.DataFrame([res_mean, res_median], index=['Historical Mean', 'Historical Median'])
    
    return results_df, pred_mean, pred_median

def predict_recent_mean_baseline(train_df, target_df): #mean sales per product in last 28 days
    dates = pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=28)]
    recent_means = recent.groupby('unique_id')['sales'].mean()
    global_mean = train_df['sales'].mean()
    
    preds = target_df['unique_id'].map(recent_means).fillna(global_mean)
    return preds.values

def predict_recent_median_baseline(train_df, target_df): #median sales per product in last 28 days
    dates = pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=28)]
    recent_medians = recent.groupby('unique_id')['sales'].median()
    global_median = train_df['sales'].median()
    
    preds = target_df['unique_id'].map(recent_medians).fillna(global_median)
    return preds.values
    
def predict_ridge_baseline(train_df, target_df):
    #ridge with price, discount and calendar features
    features = ['price_norm', 'max_discount', 'holiday', 'shops_closed', 'school_holidays']
    model = Ridge()
    model.fit(train_df[features].fillna(0), train_df['sales'])
    preds = model.predict(target_df[features].fillna(0))
    preds = np.clip(preds, 0, None) #no negative sales
    return preds


def get_feature_cols(df):
    #keep only numeric feature columns for tree models
    exclude_cols = [
        'unique_id', 'product_unique_id', 'date', 'sales', 'availability', 'weight',
        'warehouse', 'L1_category_name_en', 'L2_category_name_en'
    ]
    return [col for col in df.columns if col not in exclude_cols]


def predict_decision_tree(train_df, target_df, feature_cols, max_depth=10, recent_days=90):
    #use recent window so single tree captures current sales level and trains fast
    dates = pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=recent_days)]
    recent = recent.dropna(subset=['lag_14'])

    X_train = recent[feature_cols].fillna(0)
    y_train = recent['sales'].values
    X_target = target_df[feature_cols].fillna(0)

    model = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=10, random_state=42)
    if 'weight' in recent.columns:
        train_weights = recent['weight'].fillna(1.0).values
        model.fit(X_train, y_train, sample_weight=train_weights)
    else:
        train_weights = None
        model.fit(X_train, y_train)

    train_preds = np.clip(model.predict(X_train), 0, None)
    train_wmae = calculate_metrics(y_train, train_preds, train_weights)['WMAE']

    preds = model.predict(X_target)
    preds = np.clip(preds, 0, None) #no negative sales
    return preds, train_wmae


def predict_random_forest(train_df, target_df, feature_cols, n_estimators=60, max_depth=14, recent_days=120):
    #average multiple trees to reduce single tree overfitting
    dates=pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=recent_days)]
    recent = recent.dropna(subset=['lag_14'])

    X_train = recent[feature_cols].fillna(0)
    y_train = recent['sales'].values
    X_target= target_df[feature_cols].fillna(0)

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=10,
        max_samples=0.4,
        n_jobs=-1,
        random_state=42
    )
    if 'weight' in recent.columns:
        model.fit(X_train, y_train, sample_weight=recent['weight'].fillna(1.0).values)
    else:
        model.fit(X_train, y_train)

    preds = model.predict(X_target)
    preds = np.clip(preds, 0, None) #no negative sales
    return preds


def predict_lightgbm(train_df, target_df, feature_cols, params=None, use_weights=True, recent_days=365):
    #train lightgbm on recent window with optional product weights
    dates=pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=recent_days)]
    recent = recent.dropna(subset=['lag_14'])

    #lightgbm handles missing values natively
    X_train = recent[feature_cols]
    y_train = recent['sales'].values
    X_target= target_df[feature_cols]

    lgb_params = {
        'objective': 'regression_l1',
        'n_estimators': 300,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }
    if params is not None:
        lgb_params.update(params)

    model = LGBMRegressor(**lgb_params)
    if use_weights and 'weight' in recent.columns:
        model.fit(X_train, y_train, sample_weight=recent['weight'].fillna(1.0).values)
    else:
        model.fit(X_train, y_train)

    preds = model.predict(X_target)
    preds = np.clip(preds, 0, None) #no negative sales
    return preds


def predict_ridge_features(train_df, target_df, feature_cols, alpha=1.0, recent_days=365):
    #re-test ridge from assignment 1 using new lag and rolling features
    dates=pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=recent_days)]
    recent = recent.dropna(subset=['lag_14'])

    scaler = StandardScaler()
    X_train = scaler.fit_transform(recent[feature_cols].fillna(0))
    y_train = recent['sales'].values
    X_target= scaler.transform(target_df[feature_cols].fillna(0))

    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    preds = model.predict(X_target)
    preds = np.clip(preds, 0, None) #no negative sales
    return preds


def predict_xgboost(train_df, target_df, feature_cols, params=None, use_weights=False, recent_days=365):
    #train xgboost hist on recent window without filling missing lags
    dates=pd.to_datetime(train_df['date'])
    recent = train_df[dates > dates.max() - pd.Timedelta(days=recent_days)]
    recent = recent.dropna(subset=['lag_14'])

    X_train = recent[feature_cols]
    y_train = recent['sales'].values
    X_target= target_df[feature_cols]

    xgb_params = {
        'objective': 'reg:absoluteerror',
        'tree_method': 'hist',
        'n_estimators': 600,
        'learning_rate': 0.05,
        'max_depth': 8,
        'random_state': 42,
        'n_jobs': -1
    }
    if params is not None:
        xgb_params.update(params)

    model = XGBRegressor(**xgb_params)
    if use_weights and 'weight' in recent.columns:
        model.fit(X_train, y_train, sample_weight=recent['weight'].fillna(1.0).values)
    else:
        model.fit(X_train, y_train)

    preds = model.predict(X_target)
    preds = np.clip(preds, 0, None) #no negative sales
    return preds
