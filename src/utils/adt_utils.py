from pandas.tseries.offsets import DateOffset
import pandas as pd
import numpy as np

def calculate_property(df_opt,current_month,months_back=6,train_adt=False,verbose=False):
    df = df_opt.copy()
    df['gaming_month'] = pd.to_datetime(df['gaming_month'])
    df['player_id'] = df['player_id'].astype('category')
    df['days_played'] = df['days_played'].astype('int16')
    df['theo_win'] = df['theo_win'].astype('float32')

    current_month = pd.Timestamp(current_month) 

    if train_adt:
        start_month = current_month - DateOffset(months=months_back)
        end_month = start_month + DateOffset(months=6)

    else:
        start_month = current_month - DateOffset(months=months_back)
        end_month = start_month + DateOffset(months=5)
    
    if verbose:
        print(start_month,end_month)

    mask = (df['gaming_month']<=end_month) & (df['gaming_month'] >= start_month)
    df_filter = df[mask].copy()
    if df_filter.empty:
        return None

    agg_dict = {
        f'total_theo_{months_back}m':('theo_win','sum'),
        f'total_win_{months_back}m':('win','sum'),
        f'total_credits_used_{months_back}m':('credits_used','sum'),
        f'days_played_{months_back}m':('days_played','sum'),  
        f'months_played_{months_back}m':('gaming_month','nunique'),
    }
    result = df_filter.groupby('player_id').agg(**agg_dict).reset_index()
    result[f'gaming_month'] = current_month

    return result

def calculate_all(df_opt,test_df,months_look_back=[6],train_adt=False,verbose=False):
    big_df = []
    for i in test_df['gaming_month'].unique():
        if verbose:
            print('for',i)
        for j in months_look_back:
            x = calculate_property(df_opt=df_opt,
                                   current_month=i,
                                   months_back=j,
                                   verbose=verbose,
                                   train_adt=train_adt)
            
            if isinstance(x,pd.DataFrame):
                metric_cols = [col for col in x.columns if col not in ['player_id', 'gaming_month']]
                x = x[['player_id', 'gaming_month'] + metric_cols]
                x = x.set_index(['player_id', 'gaming_month'])

                big_df.append(x)
        if verbose:
            print('*'*30)
            
            
    merged_df = pd.concat(big_df, axis=0).reset_index()
    if train_adt:
        for i in months_look_back:
            merged_df[f'train_adt_{i}m'] = (merged_df[f'total_theo_{i}m'] - merged_df[f'total_credits_used_{i}m']) / merged_df[f'days_played_{i}m']
            
            cols = [i for i in merged_df.columns if i.startswith('train_adt')]
        merged_df = merged_df[['player_id', 'gaming_month']+cols]
        merged_df.dropna(subset=cols,how='all',inplace=True)
        return merged_df                
    else:
        combined_df = merged_df.groupby(['player_id', 'gaming_month'], as_index=False).first()

    
    return combined_df