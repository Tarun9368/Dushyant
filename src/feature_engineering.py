import json
import pandas as pd
import numpy as np
import os
from src.utils.adt_utils import calculate_all
from src.utils.rds_data_loader import read_rds_table

def finding_train_adt(data, property_name,**kwargs) -> pd.DataFrame:
    data = data.copy()
    data['gaming_month'] = data['gamingdate'].to_numpy().astype('datetime64[M]')
    daily_play = data.groupby(['player_id', 'gamingdate']).agg(
    time_played=('time_played', 'sum'),
    theo_win=('theo_win', 'sum'),
    credits_used=('credits_used', 'sum')
    ).reset_index()

    test_start_date = kwargs['test_start_date']
    test_end_date = kwargs['test_end_date']
    

    daily_play['gaming_month'] = daily_play['gamingdate'].to_numpy().astype('datetime64[M]')
    daily_play = daily_play[(daily_play['gamingdate']<test_start_date)]
    test_df_adt = data[(data['gamingdate'] >= test_start_date) & (data['gamingdate'] <= test_end_date)]
    test_df_adt['gaming_month'] = test_df_adt['gamingdate'].to_numpy().astype('datetime64[M]')

    monthly_df = data.groupby(['player_id', 'gaming_month']).agg(
        credits_used=('credits_used','sum'),
        win=('win','sum'),
        days_played=('gamingdate','nunique'),
        theo_win=('theo_win', 'sum')  # Target variable
        ).reset_index()
    monthly_df.sort_values(by=['player_id', 'gaming_month'],inplace=True)

    property_adt_months = kwargs.get('property_adt_months')
    property_adt = calculate_all(monthly_df,test_df_adt,months_look_back=property_adt_months,verbose=False)

    for i in property_adt_months:
        property_adt[f'property_adt_{i}m'] = (property_adt[f'total_theo_{i}m'] - property_adt[f'total_credits_used_{i}m']) / property_adt[f'days_played_{i}m']
        property_adt[f'avg_credits_used_{i}m'] = (property_adt[f'total_credits_used_{i}m']) / property_adt[f'days_played_{i}m']
    
    property_adt['property_adt'] = property_adt[f'property_adt_{property_adt_months[0]}m']
    property_adt['avg_credits_used'] = property_adt[f'avg_credits_used_{property_adt_months[0]}m']
    for i in property_adt_months:    
        col = f'property_adt_{i}m'
        property_adt['property_adt'] = property_adt['property_adt'].combine_first(property_adt[col])
        col = f'avg_credits_used_{i}m'
        property_adt['avg_credits_used'] = property_adt['avg_credits_used'].combine_first(property_adt[col])

    property_adt['avg_credits_used'] = property_adt['avg_credits_used_6m'].combine_first(
                                    property_adt['avg_credits_used_12m']).combine_first(property_adt['avg_credits_used_18m'])

    def calculate_train_adt():
        train_adt_1 = calculate_all(monthly_df,daily_play,months_look_back=[6,12,18])
        
        train_adt_2 = calculate_all(monthly_df,daily_play,months_look_back=[24,30,36])
        
        train_adt_df = [train_adt_1,train_adt_2]
        train_adt = pd.concat(train_adt_df, axis=0).reset_index()
        for i in [6,12,18,24,30,36]:
            train_adt[f'train_adt_{i}m'] = (train_adt[f'total_theo_{i}m'] - train_adt[f'total_credits_used_{i}m']) / train_adt[f'days_played_{i}m']
        train_adt.sort_values(['player_id','gaming_month'],ascending=False,inplace=True)
        train_adt.drop_duplicates('player_id',keep='first',inplace=True)
        train_adt['train_adt'] = train_adt['train_adt_6m'].combine_first(
                                            train_adt['train_adt_12m']).combine_first(
                                            train_adt['train_adt_18m']).combine_first(
                                            train_adt['train_adt_24m']).combine_first(
                                            train_adt['train_adt_30m']).combine_first(
                                            train_adt['train_adt_36m'])
        return train_adt
    train_adt = calculate_train_adt()
    train_adt.sort_values(['player_id','gaming_month'],ascending=False,inplace=True)
    train_adt.drop_duplicates('player_id',keep='first',inplace=True)
    train_adt['train_adt'] = train_adt['train_adt_6m'].combine_first(
                                        train_adt['train_adt_12m']).combine_first(
                                        train_adt['train_adt_18m']).combine_first(
                                        train_adt['train_adt_24m']).combine_first(
                                        train_adt['train_adt_30m']).combine_first(
                                        train_adt['train_adt_36m'])
    
    def player_segmentation(adt_range):
        player_list = {}
        for i in range(len(adt_range)-1):
            player_list[i] = train_adt[train_adt['train_adt'].between(adt_range[i],adt_range[i+1])]['player_id'].unique().tolist()
        player_list[3] = train_adt[train_adt['train_adt'].between(-np.inf,0)]['player_id'].unique().tolist()
        player_list[4] = train_adt[train_adt['train_adt'].isna()]['player_id'].unique().tolist()
        return player_list

    adt_range = kwargs.get('adt_range')

    player_list = player_segmentation(adt_range=adt_range)

    if not os.path.exists(f"properties/{property_name}/processed_data"):
        os.makedirs(f"properties/{property_name}/processed_data")
    
    property_adt_path = kwargs.get('property_adt_path')
    property_adt.to_csv(f"properties/{property_name}/{property_adt_path}",index=False)
    player_list_path = kwargs.get('player_list_path')
    with open(f"properties/{property_name}/{player_list_path}", 'w') as f:
        json.dump(player_list, f)
    return data

def create_pii_features(data, property_name,**kwargs) -> pd.DataFrame:
    data = data.copy()
    categorical_cols = kwargs.get('categorical_cols',[])
    if categorical_cols:
        pii_df = data[categorical_cols].drop_duplicates()
        if property_name in ['black_oak']:
            pii_df['label'] = pii_df['label'].str.strip('\n')
            
            pii_df.loc[pii_df['gender'] == 'F', 'gender'] = 0
            pii_df.loc[pii_df['gender'] == 'M', 'gender'] = 1
            pii_df.loc[pii_df['gender'] == 'm', 'gender'] = 1
            pii_df.loc[~pii_df['gender'].isin([0,1]), 'gender'] = 2

            pii_df.loc[pii_df['label'] == 'Classic Tier', 'label'] = 0
            pii_df.loc[pii_df['label'] == 'Emerald Tier', 'label'] = 1
            pii_df.loc[pii_df['label'] == 'Gold Tier', 'label'] = 2
            pii_df.loc[pii_df['label'] == 'Platinum Tier', 'label'] = 3
            pii_df.loc[pii_df['label'] == 'Diamond Tier', 'label'] = 4

        pii_df.drop_duplicates('player_id',inplace=True)
        pii_df.fillna(0,inplace=True)
        pii_features_path = kwargs.get('pii_features_path')
        pii_df.to_csv(f"properties/{property_name}/{pii_features_path}",index=False)    
    return data

def daily_features(data, property_name,**kwargs) -> pd.DataFrame:
    data = data.copy()
    daily_df = data.groupby(['player_id', 'gamingdate']).agg(
        coin_in=('coin_in', 'sum'),
        coin_out=('coin_out', 'sum'),
        num_sessions=('player_id', 'count'),
        credits_used=('credits_used','sum'),
        points_earned=('points_earned','sum'),
        avg_session_duration=('time_played', 'mean'),
        time_played=('time_played', 'sum'),
        win=('win','sum'),
        jackpot=('jackpot','sum'),
        # miles=('miles','mean'),
        theo_win=('theo_win', 'sum')  # Target variable
        ).reset_index()
    daily_df.sort_values(by=['player_id', 'gamingdate'],inplace=True)
    daily_df = daily_df.reset_index(drop=True)
    daily_df['theo_win_label'] = daily_df.groupby('player_id')['theo_win'].shift(-1)
    pii_features_path = kwargs.get('pii_features_path')
    if os.path.exists(f"properties/{property_name}/{pii_features_path}"):
        pii_df = pd.read_csv(f"properties/{property_name}/{pii_features_path}")
        daily_df = pd.merge(left=daily_df,right=pii_df,on='player_id')

    test_start_date = kwargs['test_start_date']
    test_end_date = kwargs['test_end_date']
    train_start_date = kwargs['train_start_date']
    train_end_date = kwargs['train_end_date']

    
    daily_df['avg_bet'] = daily_df['coin_in'] / daily_df['num_sessions']
    daily_df['avg_bet_time'] = daily_df['coin_in'] / (daily_df['time_played']/60)

    daily_df['reinvestment'] = daily_df['credits_used'] / daily_df['theo_win']
    daily_df['hold'] = daily_df['theo_win'] / daily_df['coin_in']

    daily_df['theo_win_ratio'] = daily_df['theo_win'] / daily_df['win']
    daily_df['min_playdays'] = daily_df['time_played'] / daily_df['num_sessions']

    daily_df['theo_win_time'] = daily_df['theo_win'] / daily_df['time_played'] 

    daily_df['gaming_month_feature'] = daily_df['gamingdate'].dt.to_period('M')  # Format as 'YYYY-MM'
    
    # Compute total theo_win and total plays per month
    monthly_avg_theo = daily_df.groupby(['player_id', 'gaming_month_feature']).agg(
        total_theo_win=('theo_win', 'sum'),  
        total_coin_in=('coin_in','sum'),
        total_win=('win','sum'),
        total_plays=('gamingdate', 'count'),
        total_time_played=('time_played','sum'),
        total_credits_used=('credits_used','sum'),
        coin_in_std=('coin_in','std'),
        theo_win_std=('theo_win','std'),
        max_theo_win=('theo_win','max')
    ).reset_index()

    # Compute average theo_win per play

    monthly_avg_theo['avg_theo_win_per_month'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_plays']


    monthly_avg_theo['avg_theo_win_to_time_played'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_time_played']
    monthly_avg_theo['avg_theo_win_to_credits_used'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_credits_used']

    monthly_avg_theo['max_theo_ratio'] = monthly_avg_theo['max_theo_win'] / monthly_avg_theo['avg_theo_win_per_month']

    monthly_avg_theo['total_theo_win_diff'] = monthly_avg_theo.groupby('player_id')['total_theo_win'].diff()
    monthly_avg_theo['total_coin_in_diff'] = monthly_avg_theo.groupby('player_id')['total_coin_in'].diff()
    monthly_avg_theo['plays_diff'] = monthly_avg_theo.groupby('player_id')['total_plays'].diff()

    monthly_avg_theo['month_start_date'] = monthly_avg_theo['gaming_month_feature']
    monthly_avg_theo['days_in_month'] = monthly_avg_theo['month_start_date'].dt.days_in_month
    monthly_avg_theo['plays_per_day'] = monthly_avg_theo['total_plays'] / monthly_avg_theo['days_in_month']

    # SAFE SHIFTING
    cols_to_shift = [
        "total_theo_win", "total_coin_in","total_win", "total_plays", 
        
        'total_time_played','avg_theo_win_to_time_played',
        'avg_theo_win_to_credits_used','total_credits_used',
        
        "max_theo_win", "avg_theo_win_per_month", "max_theo_ratio", 
        "coin_in_std", "theo_win_std", "total_theo_win_diff", 
        "total_coin_in_diff", "plays_diff","plays_per_day"
    ]

    for col in cols_to_shift:
        monthly_avg_theo[col] = monthly_avg_theo.groupby('player_id')[col].shift(1)

    monthly_avg_theo['theo_win_bin'] = pd.qcut(monthly_avg_theo['avg_theo_win_per_month'], q=5, labels=["very low","low", "medium", "high","very high"])
    monthly_avg_theo['theo_win_bin'] = monthly_avg_theo['theo_win_bin'].astype(str)

    daily_df = daily_df.merge(right=monthly_avg_theo.drop(columns=['month_start_date', 'days_in_month']), 
                            on=['player_id','gaming_month_feature'],
                            how='left')

    # # Fill missing values
    daily_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    daily_df.fillna(0, inplace=True)
    
    daily_df['bad_row'] = ((daily_df['coin_in'] == 0) | (daily_df['coin_out'] == 0)).astype(int)    

    target = 'theo_win_label'
    _ = list(daily_df.columns)
    features = [i for i in _ if i not in ['player_id',
                                        'theo_win_label',
                                        'gaming_month_feature',
                                        'gamingdate',
                                        ]]
    
    feature_dict = {0:['coin_in','coin_out','num_sessions','credits_used','points_earned','avg_session_duration','time_played','win','theo_win',
                       'avg_bet','avg_bet_time','reinvestment','hold','theo_win_ratio','min_playdays',
                       'gender','label','lifetime','state','city','zip',
                       ]
               }
    
    train_df = daily_df[(daily_df['gamingdate'] >= train_start_date) & (daily_df['gamingdate'] <= train_end_date)]
    test_df = daily_df[(daily_df['gamingdate'] >= test_start_date) & (daily_df['gamingdate'] <= test_end_date)]
    
    train_path = kwargs.get('train_path')
    test_path = kwargs.get('test_path')
    train_df.to_csv(f"properties/{property_name}/{train_path}",index=False)
    test_df.to_csv(f"properties/{property_name}/{test_path}",index=False)
    return daily_df

# --- registry of available feature functions ---
FEATURE_FUNCTIONS = {
    "finding_train_adt": finding_train_adt,
    "create_pii_features": create_pii_features,
    "daily_features": daily_features,
}

def run(data,cfg,property_name):
    if not data:
        data = read_rds_table('player_data')
    print(data.head())
    for step in cfg:
        func_name = step["func"]
        params = step.get("params", {})

        if func_name not in FEATURE_FUNCTIONS:
            raise ValueError(f"Unknown feature function: {func_name}")

        func = FEATURE_FUNCTIONS[func_name]
        data = func(data, property_name,**params)

    return data
