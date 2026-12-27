import pandas as pd
import numpy as np

def load_data(file_path): # function to load data
    df = pd.read_csv(file_path)
    return df
def check_missing(df): # check columns with missing values
    missing = df.isnull().sum()
    return missing[missing > 0]

def clean_calendar(calendar_df):
    cal = calendar_df.copy()
    #holiday is 1 but name is missing, we dont know which holiday it is
    cond = (cal['holiday'] == 1) & (cal['holiday_name'].isnull())
    
    cal.loc[cond, 'holiday_name'] = 'Unknown Holiday'
    cal['holiday_name'] = cal['holiday_name'].fillna('No Holiday')
    return cal

def clean_sales(sales_df, is_train=True):
    df = sales_df.copy()
    if is_train:
        df = df.dropna(subset=['sales', 'total_orders'], how='all')
    discount_cols = [
        'type_0_discount', 'type_1_discount', 'type_2_discount',
        'type_3_discount', 'type_4_discount', 'type_5_discount', 'type_6_discount'
    ]
    #fixing negative discounts
    for col in discount_cols:
        df.loc[df[col] < 0, col] = 0.0
        df.loc[df[col] > 1, col] = 1.0
    df['max_discount'] = df[discount_cols].max(axis=1)
    return df

def normalize_price(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    #min max scaling for each warehouse, min and max only from train so test uses the same scale
    min_price = train_df.groupby('warehouse')['sell_price_main'].min()
    max_price = train_df.groupby('warehouse')['sell_price_main'].max()
    train_min = train_df['warehouse'].map(min_price)

    train_max = train_df['warehouse'].map(max_price)
    train_df['price_norm'] = (train_df['sell_price_main'] - train_min) / (train_max - train_min)
    test_min = test_df['warehouse'].map(min_price)
    test_max = test_df['warehouse'].map(max_price)

    test_df['price_norm'] = (test_df['sell_price_main'] - test_min) / (test_max - test_min)
    
    return train_df, test_df


def merge_tables(sales_df, inventory_df, calendar_df): #merge sales with inventory and calendar on id and date
    inv_cols = inventory_df[['unique_id', 'product_unique_id', 'L1_category_name_en', 'L2_category_name_en']]
    cal_cols = calendar_df[['date', 'warehouse', 'holiday', 'shops_closed', 'winter_school_holidays', 'school_holidays']]
    df = sales_df.merge(inv_cols, on='unique_id', how='left')
    df = df.merge(cal_cols, on=['date', 'warehouse'], how='left')
    return df

def add_date_features(df):
    df= df.copy()
    dates = pd.to_datetime(df['date'])
    df['day_of_week'] = dates.dt.dayofweek #0=monday 6=sunday
    df['day_of_month'] = dates.dt.day #1-31
    df ['month'] = dates.dt.month 
    df['is_weekend'] = (df['day_of_week'] >=5).astype(int) #1 if weekend, astype int to convert true/false into 0 and 1

    #add cyclical features for day of month, month of year and day of week
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 31)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    return df

def encode_categories(train_df, test_df):
    train_df= train_df.copy()
    test_df=test_df.copy()
    category_cols = ['warehouse', 'L1_category_name_en', 'L2_category_name_en']

    for col in category_cols:
        categories= sorted(train_df[col].dropna().unique()) #taking values from train only to not leak data
        category_map = {catg: i for i, catg in enumerate(categories)} #change categories to int 
        train_df[col + '_code'] = train_df[col].map(category_map).fillna(-1).astype(int) #fillna -1 for unknown categories in test set
        test_df[col + '_code'] = test_df[col].map(category_map).fillna(-1).astype(int)

    return train_df, test_df

def add_lag_rolling(train_df, test_df):
    tr =train_df.copy()
    ts= test_df.copy()
    tr['is_train']=1
    ts['is_train']=0
    tr['original_index'] =np.arange(len(tr)) #to create a column with original index 
    ts['original_index'] =np.arange(len(ts))

    combined =pd.concat([tr, ts], ignore_index=True) #combine train and test to calc lag and rolling
    del tr, ts
    combined = combined.sort_values(['unique_id', 'date']).reset_index(drop=True)
    group= combined.groupby('unique_id')['sales']
    combined['lag_14'] = group.shift(14)
    combined['lag_21'] = group.shift(21)
    combined['lag_28'] = group.shift(28)

    group_14 =combined.groupby('unique_id')['lag_14'] #calculate rolling mean and median on lag_14 to avoid data leakage we dont want to use current sales to predict future sales
    combined['rolling14_mean_7'] = group_14.rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
    combined['rolling14_mean_28'] = group_14.rolling(28, min_periods=1).mean().reset_index(level=0, drop=True)
    combined['rolling14_median_28'] = group_14.rolling(28, min_periods=1).median().reset_index(level=0, drop=True)
    combined['rolling14_std_28'] = group_14.rolling(28, min_periods=1).std().reset_index(level=0, drop=True).fillna(0)

    group_28 = combined.groupby('unique_id')['sell_price_main'] #calculate rolling mean of price for each product to create a price ratio feature
    combined['rolling_price_28'] = group_28.rolling(28, min_periods=1).mean().reset_index(level=0, drop=True)
    combined['price_ratio'] = (combined['sell_price_main']/ combined['rolling_price_28'].replace(0, np.nan)).fillna(1.0)
    #if price is 0 or rolling price is 0 we set ratio to 1 to avoid division by zero

    discount_cols = [
        'type_0_discount', 'type_1_discount', 'type_2_discount',
        'type_3_discount', 'type_4_discount', 'type_5_discount', 'type_6_discount'
    ]
    combined['discount_count'] = (combined[discount_cols] > 0).sum(axis=1) #number of active discounts on that day

    combined['ewm_lag_14'] = group_14.ewm(span=14, min_periods=1).mean().reset_index(level=0, drop=True) #add exponential weighted mean of lag_14 to capture recent trends in sales

    float_cols = ['lag_14', 'lag_21', 'lag_28', 'rolling14_mean_7', 'rolling14_mean_28', 'rolling14_median_28', 'rolling14_std_28', 'price_ratio', 'ewm_lag_14', 'rolling_price_28']
    combined[float_cols] = combined[float_cols].astype('float32') 
    
    new_train = combined[combined['is_train'] == 1].sort_values('original_index').drop(columns=['is_train', 'original_index']).reset_index(drop=True)
    new_test = combined[combined['is_train'] == 0].sort_values('original_index').drop(columns=['is_train', 'original_index', 'sales', 'availability'], errors='ignore').reset_index(drop=True)

    return new_train, new_test

def add_calendar_features(df, calendar_df):
    calendar = calendar_df.copy()
    calendar = calendar.sort_values(['warehouse', 'date']) #sort by warehouse and date so days are in order for each warehouse

    #shift -1 looks at tomorrow, shift 1 looks at yesterday
    cal_group = calendar.groupby('warehouse')
    calendar['before_holiday'] = cal_group['holiday'].shift(-1).fillna(0).astype(int)
    calendar['after_holiday'] = cal_group['holiday'].shift(1).fillna(0).astype(int)
    calendar['before_shops_closed'] = cal_group['shops_closed'].shift(-1).fillna(0).astype(int)
    calendar['after_shops_closed'] = cal_group['shops_closed'].shift(1).fillna(0).astype(int)

    cal_cols = calendar[['date', 'warehouse', 'before_holiday', 'after_holiday', 'before_shops_closed', 'after_shops_closed']]
    df = df.merge(cal_cols, on=['date', 'warehouse'], how='left')
    return df


def add_date_lags(train_df, test_df):
    #exact calendar day lags (14, 21, 28 days) so missing closed days dont shift weekdays
    tr =train_df.copy()
    ts= test_df.copy()
    tr['is_train']=1
    ts['is_train']=0
    tr['original_index'] =np.arange(len(tr))
    ts['original_index'] =np.arange(len(ts))

    combined = pd.concat([tr, ts], ignore_index=True)
    del tr, ts
    combined['date_dt'] = pd.to_datetime(combined['date'])

    past_sales = combined[['unique_id', 'date_dt', 'sales']].copy()
    for d in [14, 21, 28]:
        tmp = past_sales.copy()
        tmp['date_dt'] = tmp['date_dt'] + pd.Timedelta(days=d)
        tmp = tmp.rename(columns={'sales': f'cal_lag_{d}'})
        combined = combined.merge(tmp, on=['unique_id', 'date_dt'], how='left')
        combined[f'cal_lag_{d}'] = combined[f'cal_lag_{d}'].astype('float32')

    combined['cal_lag_mean'] = combined[['cal_lag_14', 'cal_lag_21', 'cal_lag_28']].mean(axis=1).astype('float32')
    combined = combined.drop(columns=['date_dt'])

    new_train = combined[combined['is_train'] == 1].sort_values('original_index').drop(columns=['is_train', 'original_index']).reset_index(drop=True)
    new_test = combined[combined['is_train'] == 0].sort_values('original_index').drop(columns=['is_train', 'original_index', 'sales', 'availability'], errors='ignore').reset_index(drop=True)
    return new_train, new_test


